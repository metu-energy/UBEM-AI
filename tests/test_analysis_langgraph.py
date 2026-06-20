
import sys
import os
import unittest
from unittest.mock import MagicMock
import pandas as pd

# Add flask-server to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tools.data_analysis_tool import DataAnalysisTool

class TestDataAnalysisLangGraph(unittest.TestCase):
    def setUp(self):
        self.mock_llm = MagicMock()
        # langgraph needs an LLM that has .bind_tools()
        self.mock_llm.bind_tools = MagicMock()
        self.mock_orchestrator = MagicMock()
        self.tool = DataAnalysisTool(self.mock_llm, self.mock_orchestrator)
        
    def test_smart_analysis_agent_imports(self):
        # Create dummy data
        df = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})
        
        print("Attempting to call smart_analysis_agent...")
        try:
            # This will fail because mock_llm isn't a real ChatModel for langgraph
            # But we want to fail AFTER imports
            self.tool.smart_analysis_agent(user_query="test", data=df)
        except ImportError as e:
            self.fail(f"ImportError occurred: {e}")
        except Exception as e:
            print(f"Caught expected exception (not ImportError): {type(e).__name__}: {e}")
            # If we get here, imports passed!
            pass

if __name__ == '__main__':
    unittest.main()
