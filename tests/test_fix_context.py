
import sys
import os
import unittest
import pandas as pd
from unittest.mock import MagicMock, patch

# Adjust path to find modules
sys.path.append('/home/icevik/Desktop/ubem-chat/flask-server')

# Mock missing dependencies
sys.modules['langgraph'] = MagicMock()
sys.modules['langgraph.checkpoint'] = MagicMock()
sys.modules['langgraph.checkpoint.memory'] = MagicMock()
sys.modules['langgraph.graph'] = MagicMock()
sys.modules['langgraph.prebuilt'] = MagicMock()
sys.modules['langchain'] = MagicMock()
sys.modules['sklearn'] = MagicMock()
sys.modules['sklearn.metrics'] = MagicMock()
sys.modules['sklearn.preprocessing'] = MagicMock()
sys.modules['torch'] = MagicMock()

class TestContextAwareFiltering(unittest.TestCase):
    def setUp(self):
        # Mock dependencies
        self.mock_llm = MagicMock()
        self.mock_db_manager = MagicMock()
        self.mock_db_manager.create_session_db.return_value = {
            'db_type': 'mysql', 'user': 'root', 'password': '', 'host': 'localhost', 'database': 'test_db'
        }
        self.mock_db_manager.baseline_config = {}
        
        # Patch SQLGenerator
        with patch('tools.sql_generator.SQLGenerator') as MockSQLGen:
            self.mock_sql_gen_instance = MockSQLGen.return_value
            self.mock_sql_gen_instance.generate_sql_with_debugging.return_value = (
                "SELECT * FROM baseline WHERE building_id IN ('3_6', '7_18')", 
                {"debugging_used": False}
            )
            
            # Import Orchestrator
            from intelligent_orchestrator import IntelligentOrchestrator
            
            # Mock tools created inside Orchestrator
            with patch('intelligent_orchestrator.FiltrationTool') as MockFiltrationTool:
                self.orchestrator = IntelligentOrchestrator(
                    llm=self.mock_llm, 
                    db_manager=self.mock_db_manager
                )
                self.orchestrator.session_filtration_tool = MockFiltrationTool.return_value
                self.orchestrator.session_filtration_tool.run.return_value = {
                    "data": pd.DataFrame({'id': [1]}),
                    "metadata": {}
                }
                
                # Mock supports_context detection
                # We need the mock tool's run method to have a signature checkable by inspect
                # But since it's a MagicMock, inspect.signature works but might not have params
                # We can skip that check by tricking the orchestrator logic or just mocking _execute_filter_step logic test directly?
                # Actually let's just integration test _execute_filter_step
                
    def test_execute_filter_step_parsing(self):
        """Test the exact failure case from logs"""
        
        # Construct context exactly as in logs
        # Log: content="{'method': 'iqr', ...}"
        
        message_content = """{'method': 'iqr', 'outliers_detected': {'2050_iod': {'count': 12, 'percentage': 2.0236087689713322, 'lower_bound': 0.49, 'upper_bound': 1.65, 'min_outlier': 0.43, 'max_outlier': 2.03, 'indices': [36, 99], 'outlier_ids': ['3_6', '7_18', '8_1'], 'id_type': 'building_id', 'details': [{'value': 0.46, 'building_id': '3_6'}]}}}"""
        
        # Smart Agent returns 'messages' list where each message is a stringified object
        context = {
            "analysis_results": {
                "results": {
                    "messages": [
                        "content='You are an advanced agent...'",
                        f'content="{message_content}" name=\'detect_outliers\''
                    ]
                }
            }
        }
        
        print("\n--- Running Test ---")
        result = self.orchestrator._execute_filter_step(
            query="Filter those outliers",
            parameters={},
            use_cached_data=False,
            context=context
        )
        
        # Check if Orchestrator injected the IDs into the query
        # We can verify this by checking the call args to tool.run
        args = self.orchestrator.session_filtration_tool.run.call_args
        called_query = args[0][0]
        print(f"Called Query: {called_query}")
        
        self.assertIn("STRICTLY FILTER FOR THESE BUILDING_ID", called_query)
        self.assertIn("3_6", called_query)
        self.assertIn("7_18", called_query)

    def test_execute_filter_step_scalar_injection(self):
        """Test injection of scalar statistics from summary_stats"""
        
        # Message content with summary stats
        message_content = """{'summary_statistics': {'2050_heat': {'median': 51.99, 'mean': 60.5, 'q90': 73.72}}}"""
        
        context = {
            "analysis_results": {
                "results": {
                    "messages": [
                        f'content="{message_content}" name=\'summary_stats\''
                    ]
                }
            }
        }
        
        print("\n--- Running Scalar Injection Test ---")
        result = self.orchestrator._execute_filter_step(
            query="Filter above median",
            parameters={},
            use_cached_data=False,
            context=context
        )
        
        args = self.orchestrator.session_filtration_tool.run.call_args
        called_query = args[0][0]
        print(f"Called Query: {called_query}")
        
        self.assertIn("Use derived value MEDIAN for 2050_heat = 51.99", called_query)
        self.assertIn("Use derived value MEAN for 2050_heat = 60.5", called_query)
        self.assertIn("Use derived value Q90 for 2050_heat = 73.7", called_query)

if __name__ == '__main__':
    unittest.main()
