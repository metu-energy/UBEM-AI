import os
from flask import flash
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

class LLMManager:
    """
    Singleton class to manage LLM instances.
    Centralizes configuration and instantiation of models.
    """
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(LLMManager, cls).__new__(cls)
            cls._instance._initialize()
        return cls._instance
    
    def _initialize(self):
        """Initialize LLM configurations from environment variables."""
        self.gemini_fast_model_name = "gemini-2.5-flash"
        self.gemini_smart_model_name = "gemini-2.5-pro"
        self.gpt_fast_model_name = "gpt-5.1-no-reasoning"
        self.gpt_smart_model_name = "gpt-5.1-high-reasoning"
        self.deepseek_fast_model_name = "deepseek-chat"
        self.deepseek_smart_model_name = "deepseek-reasoner"
        self.default_model_name = self.gemini_fast_model_name

        self.deepseek_base_url = "https://api.deepseek.com"
        self.deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
        
        # Cache instances to avoid recreating them
        self._gemini_fast_llm = None
        self._gemini_smart_llm = None
        self._gpt_fast_llm = None
        self._gpt_smart_llm = None
        self._deepseek_fast_llm = None
        self._deepseek_smart_llm = None
        self._default_llm = None

    def set_default_model(self, model_name: str):
        """Set the default model for the application."""
        if model_name not in [
            self.gemini_fast_model_name,
            self.gemini_smart_model_name,
            self.gpt_fast_model_name,
            self.gpt_smart_model_name,
            self.deepseek_fast_model_name,
            self.deepseek_smart_model_name
        ]:
            raise ValueError(f"Invalid model name: {model_name}")
        self.default_model_name = model_name
        # Invalidate cached default LLM to ensure it gets recreated with the new model
        self._default_llm = None

    def get_default_llm(self):
        """Return the default LLM instance."""
        if self._default_llm is None:
            if self.default_model_name == self.gemini_fast_model_name:
                self._default_llm = self._get_gemini_fast_llm()
            elif self.default_model_name == self.gemini_smart_model_name:
                self._default_llm = self._get_gemini_smart_llm()
            elif self.default_model_name == self.gpt_fast_model_name:
                self._default_llm = self._get_gpt_fast_llm()
            elif self.default_model_name == self.gpt_smart_model_name:
                self._default_llm = self._get_gpt_smart_llm()
            elif self.default_model_name == self.deepseek_fast_model_name:
                self._default_llm = self._get_deepseek_fast_llm()
            elif self.default_model_name == self.deepseek_smart_model_name:
                self._default_llm = self._get_deepseek_smart_llm()
        return self._default_llm

    def _get_gemini_fast_llm(self, temperature: float = 0.0) -> ChatGoogleGenerativeAI:
        if self._gemini_fast_llm is None or self._gemini_fast_llm.temperature != temperature:
            self._gemini_fast_llm = ChatGoogleGenerativeAI(
                model=self.gemini_fast_model_name,
                temperature=temperature
            )
        return self._gemini_fast_llm

    def _get_gemini_smart_llm(self, temperature: float = 1.0) -> ChatGoogleGenerativeAI:
        if self._gemini_smart_llm is None or self._gemini_smart_llm.temperature != temperature:
            self._gemini_smart_llm = ChatGoogleGenerativeAI(
                model=self.gemini_smart_model_name,
                temperature=temperature
            )
        return self._gemini_smart_llm
    
    def _get_gpt_fast_llm(self, temperature: float = 0.0) -> ChatOpenAI:
        if self._gpt_fast_llm is None or self._gpt_fast_llm.temperature != temperature:
            self._gpt_fast_llm = ChatOpenAI(
                model="gpt-5.1",
                temperature=temperature,
                model_kwargs={"reasoning_effort": "none"}
            )
        return self._gpt_fast_llm

    def _get_gpt_smart_llm(self, temperature: float = 1.0) -> ChatOpenAI:
        if self._gpt_smart_llm is None or self._gpt_smart_llm.temperature != temperature:
            self._gpt_smart_llm = ChatOpenAI(
                model="gpt-5.1",
                temperature=temperature,
                model_kwargs={"reasoning_effort": "high"}
            )
        return self._gpt_smart_llm
    
    def _get_deepseek_fast_llm(self, temperature: float = 0.0) -> ChatOpenAI:
        if self._deepseek_fast_llm is None or self._deepseek_fast_llm.temperature != temperature:
            self._deepseek_fast_llm = ChatOpenAI(
                model=self.deepseek_fast_model_name,
                temperature=temperature,
                api_key=self.deepseek_api_key,
                base_url=self.deepseek_base_url,
                max_retries=2,
                # 'deepseek-reasoner' sometimes requires specific token handling,
                # but standard ChatOpenAI integration works for general text generation.
            )
        return self._deepseek_fast_llm
    
    def _get_deepseek_smart_llm(self, temperature: float = 1.0) -> ChatOpenAI:
        if self._deepseek_smart_llm is None or self._deepseek_smart_llm.temperature != temperature:
            self._deepseek_smart_llm = ChatOpenAI(
                model=self.deepseek_smart_model_name,
                temperature=temperature,
                api_key=self.deepseek_api_key,
                base_url=self.deepseek_base_url,
                max_retries=2,
            )
        return self._deepseek_smart_llm

# Global instance
llm_manager = LLMManager()
