
import unittest
from unittest.mock import MagicMock
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Mock langgraph
sys.modules["langgraph"] = MagicMock()
sys.modules["langgraph.graph"] = MagicMock()
sys.modules["langgraph.checkpoint"] = MagicMock()
sys.modules["langgraph.checkpoint.memory"] = MagicMock()
sys.modules["langgraph.checkpoint"] = MagicMock()
sys.modules["langgraph.checkpoint.memory"] = MagicMock()
sys.modules["langgraph.prebuilt"] = MagicMock()

# Mock sklearn
sys.modules["sklearn"] = MagicMock()
sys.modules["sklearn.metrics"] = MagicMock()

# Mock torch
sys.modules["torch"] = MagicMock()
sys.modules["torch.nn"] = MagicMock()
sys.modules["torch_geometric"] = MagicMock()
sys.modules["torch_geometric.nn"] = MagicMock()
sys.modules["torch_geometric.data"] = MagicMock()

from intelligent_orchestrator import IntelligentOrchestrator

# Mock ToolMessage structure
class MockToolMessage:
    def __init__(self, content, name, tool_call_id):
        self.content = content
        self.name = name
        self.tool_call_id = tool_call_id
        self.type = 'tool'

class TestFilterParsing(unittest.TestCase):
    def setUp(self):
        self.mock_llm = MagicMock()
        self.mock_db = MagicMock()
        self.orchestrator = IntelligentOrchestrator(self.mock_llm, self.mock_db)
        self.orchestrator.baseline_filtration_tool = MagicMock()

    def test_single_quote_parsing(self):
        # This string uses single quotes, which json.loads fails on
        content = "{'method': 'iqr', 'outliers_detected': {'2050_iod': {'outlier_ids': ['ID_SINGLE_QUOTE']}}}"
        
        context = {
            "analysis_results": {
                "results": { # This mimics the nested return from data analysis
                    "messages": [
                        MockToolMessage(content, "detect_outliers", "call_1")
                    ]
                }
            }
        }
        
        # We need to adapt the test to valid context structure passed to _execute_filter_step
        # The Orchestrator extracts "results" into "analysis_results" before calling _execute_filter_step
        # So the context passed to _execute_filter_step has what was in "results"
        
        step_context = {
            "analysis_results": {
                "messages": [
                    MockToolMessage(content, "detect_outliers", "call_1")
                ]
            }
        }

        self.orchestrator._execute_filter_step("query", {}, False, step_context)
        
        call_args = self.orchestrator.baseline_filtration_tool.run.call_args
        self.assertIsNotNone(call_args, "Filter tool should have been called")
        called_query = call_args[0][0]
        
        print(f"Called Query: {called_query}")
        self.assertIn("ID_SINGLE_QUOTE", called_query)

if __name__ == '__main__':
    unittest.main()
