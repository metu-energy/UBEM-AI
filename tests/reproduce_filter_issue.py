
import unittest
from unittest.mock import MagicMock, patch
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# MOCK langgraph BEFORE importing intelligent_orchestrator
from unittest.mock import MagicMock
sys.modules["langgraph"] = MagicMock()
sys.modules["langgraph.graph"] = MagicMock()
sys.modules["langgraph.checkpoint"] = MagicMock()
sys.modules["langgraph.checkpoint.memory"] = MagicMock()

from intelligent_orchestrator import IntelligentOrchestrator

class TestFilterToolContextFix(unittest.TestCase):
    def setUp(self):
        # Mock dependencies
        self.mock_llm = MagicMock()
        self.mock_db_manager = MagicMock()
        
        # Mock the tools initialization to avoid real DB connections
        with patch('intelligent_orchestrator.SQLGenerator'), \
             patch('intelligent_orchestrator.DatabaseConnector'), \
             patch('intelligent_orchestrator.FiltrationTool'), \
             patch('intelligent_orchestrator.PredictionTool'), \
             patch('intelligent_orchestrator.VisualizationTool'), \
             patch('intelligent_orchestrator.DataAnalysisTool'), \
             patch('intelligent_orchestrator.DataCombiner'), \
             patch('intelligent_orchestrator.ClarificationAgent'), \
             patch('intelligent_orchestrator.ExplanationAgent'), \
             patch('intelligent_orchestrator.ExplainingComparisonAgent'), \
             patch('intelligent_orchestrator.IntelligentTaskDecomposer'):
            
            self.orchestrator = IntelligentOrchestrator(self.mock_llm, self.mock_db_manager)
            
        # Setup mock tools on the instance
        self.orchestrator.baseline_filtration_tool = MagicMock()
        self.orchestrator.session_filtration_tool = MagicMock()
        
    def test_outlier_id_injection_nested_structure(self):
        """Test that outlier IDs are extracted from the nested 'outliers_detected' structure"""
        
        # Context structure matching what 'analyze' tool actually returns
        context = {
            "analysis_results": {
                "outliers_detected": {
                    "2050_iod": {
                        "count": 12,
                        "outlier_ids": ["ID1", "ID2", "ID3"]
                    },
                    "uWall": {
                        "count": 5,
                        "outlier_ids": ["ID4", "ID5"]
                    }
                }
            }
        }
        
        query = "Show me details for these outliers"
        parameters = {}
        use_cached_data = False
        
        # Execute the step
        self.orchestrator._execute_filter_step(query, parameters, use_cached_data, context)
        
        # Verify call args
        # We expect the query to be modified with the IDs
        call_args = self.orchestrator.baseline_filtration_tool.run.call_args
        self.assertIsNotNone(call_args)
        
        called_query = call_args[0][0]
        print(f"Called query: {called_query}")
        
        # These assertions will currently fail, demonstrating the bug
        self.assertIn("STRICTLY FILTER FOR THESE BUILDING_ID values", called_query)
        self.assertIn("ID1", called_query)
        self.assertIn("ID4", called_query)

if __name__ == '__main__':
    unittest.main()
