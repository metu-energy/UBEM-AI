
import unittest
from unittest.mock import patch, MagicMock
import os
import sys

# Mock langchain_google_genai and langchain_openai before importing llm_manager
mock_google_genai = MagicMock()
sys.modules['langchain_google_genai'] = mock_google_genai

mock_openai_module = MagicMock()
sys.modules['langchain_openai'] = mock_openai_module

# Add flask-server to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from llm.llm_manager import LLMManager

class TestLLMManagerDefaults(unittest.TestCase):
    def setUp(self):
        # Reset singleton
        LLMManager._instance = None
    
    @patch('llm.llm_manager.os.getenv')
    def test_gpt_5_1_defaults(self, mock_getenv):
        # Setup mocks to return default if key not found
        mock_getenv.side_effect = lambda k, d=None: d
        
        manager = LLMManager()
        
        # Verify defaults
        self.assertEqual(manager.provider, "openai")
        self.assertEqual(manager.fast_model_name, "gpt-5.1")
        self.assertEqual(manager.smart_model_name, "gpt-5.1")
        self.assertEqual(manager.default_model_name, "gpt-5.1")
        
        # Mock ChatOpenAI class
        mock_chat_openai = MagicMock()
        sys.modules['langchain_openai'].ChatOpenAI = mock_chat_openai
        
        llm = manager.get_fast_llm()
        
        # Verify it calls ChatOpenAI with gpt-5.1
        mock_chat_openai.assert_called_with(model='gpt-5.1', temperature=0.0)
        self.assertEqual(llm, mock_chat_openai.return_value)

if __name__ == '__main__':
    unittest.main()
