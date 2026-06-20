import os
import logging

class PromptManager:
    @staticmethod
    def _load_prompt_from_file(file_name: str) -> str:
        file_path = os.path.join(os.path.dirname(__file__), file_name)
        logging.info(f"Loading prompt from file: {file_path}")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            logging.error(f"Prompt file not found: {file_path}")
            return "" # Return empty string or raise an error
        
    # --- Load all prompts as static attributes upon class definition ---

    # Filtration Prompts
    PARSE_QUESTION: str = _load_prompt_from_file("parse_question_prompt.txt")
    GENERATE_SQL: str = _load_prompt_from_file("generate_sql_prompt.txt")
    SQL_DEBUG: str = _load_prompt_from_file("sql_debug_prompt.txt")

    # Visualization Prompts

    PARSE_VISUALIZATION: str = _load_prompt_from_file("visualization_parse_prompt.txt")
    GENERATE_PLOTLY_CODE: str = _load_prompt_from_file("visualization_generate_plotly_prompt.txt")
    DEBUG_VISUALIZATION: str = _load_prompt_from_file("visualization_debugger_prompt.txt")

    # Prediction Prompts
    PARSE_PREDICTION: str = _load_prompt_from_file("parse_prediction_prompt.txt")
    BASELINE_PREDICTION_SQL: str = _load_prompt_from_file("baseline_prediction_sql_prompt.txt")
    MODIFICATION_AGENT: str = _load_prompt_from_file("modification_agent_prompt.txt")
    SUMMARY_AGENT: str = _load_prompt_from_file("summary_agent_prompt.txt")

    # Data Analysis Tool Prompts
    DATA_ANALYSIS_TOOL_PROMPT: str = _load_prompt_from_file("data_analysis_tool_prompt.txt")

    # Orchestrator Prompts
    CLARIFICATION_AGENT: str = _load_prompt_from_file("clarification_agent_prompt.txt")
    EXPLANATION_AGENT: str = _load_prompt_from_file("explanation_agent_prompt.txt")
    TASK_DECOMPOSITION: str = _load_prompt_from_file("task_decomposition_prompt.txt")
    COMPREHENSIVE_EXPLANATION: str = _load_prompt_from_file("comprehensive_explanation_prompt.txt")
