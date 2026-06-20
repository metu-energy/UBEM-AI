# tools/sql_debug_agent.py

import sys
import os
import logging
from typing import Dict, Any, Optional

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from prompts.prompt_manager import PromptManager

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage

class SQLDebugAgent:
    """
    LLM-powered agent that analyzes failed SQL queries and generates corrected versions.
    Designed to work with LangGraph conditional edges for automatic error recovery.
    """
    
    def __init__(self, llm: BaseChatModel):
        """Initialize the SQL debugging agent with an LLM."""
        if not llm:
            raise ValueError("LLM must be provided.")
        self.llm = llm
        self.max_debug_attempts = 3
        logging.info("SQLDebugAgent initialized successfully.")
    
    def debug_sql(self, original_query: str, failed_sql: str, error_message: str, 
                  attempt_number: int = 1) -> Dict[str, Any]:
        """
        Analyze failed SQL and generate a corrected version.
        
        Args:
            original_query: The original natural language query
            failed_sql: The SQL that failed to execute
            error_message: The error message from the database
            attempt_number: Which attempt this is (for context)
            
        Returns:
            Dict with 'corrected_sql', 'reasoning', 'success', and 'confidence'
        """
        if attempt_number > self.max_debug_attempts:
            return {
                "success": False,
                "error": f"Maximum debug attempts ({self.max_debug_attempts}) exceeded",
                "corrected_sql": None,
                "reasoning": "Could not fix SQL after multiple attempts"
            }
        
        system_prompt = PromptManager.SQL_DEBUG
        human_prompt = self._build_human_prompt(original_query, failed_sql, error_message, attempt_number)
        
        try:
            messages = [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
            response = self.llm.invoke(messages)
            
            # Parse the response
            result = self._parse_debug_response(response.content)
            result["attempt_number"] = attempt_number
            
            logging.info(f"SQL debug attempt {attempt_number}: {'Success' if result['success'] else 'Failed'}")
            return result
            
        except Exception as e:
            logging.error(f"SQL debugging failed on attempt {attempt_number}: {e}")
            return {
                "success": False,
                "error": f"Debug analysis failed: {str(e)}",
                "corrected_sql": None,
                "reasoning": "LLM debug analysis encountered an error"
            }
    
    def _build_human_prompt(self, original_query: str, failed_sql: str, 
                          error_message: str, attempt_number: int) -> str:
        """Build the human prompt for debugging."""
        return f"""## SQL Debug Request (Attempt #{attempt_number})

**Original Natural Language Query:**
{original_query}

**Failed SQL Query:**
```sql
{failed_sql}
```

**Error Message:**
```
{error_message}
```

**Task:** Analyze the error and generate a corrected SQL query that will execute successfully in MySQL 8.0+ while preserving the original intent.

Please provide your analysis and corrected SQL in the required JSON format."""

    def _parse_debug_response(self, response_content: str) -> Dict[str, Any]:
        """Parse the LLM's debug response."""
        try:
            # Extract JSON from response
            content = response_content.strip()
            if "```json" in content:
                json_start = content.find("```json") + 7
                json_end = content.find("```", json_start)
                content = content[json_start:json_end].strip()
            
            # Try to parse as JSON
            import json
            result = json.loads(content)
            
            # Validate required fields
            required_fields = ["success", "corrected_sql", "reasoning"]
            for field in required_fields:
                if field not in result:
                    raise ValueError(f"Missing required field: {field}")
            
            # Clean the SQL
            if result["corrected_sql"]:
                sql = result["corrected_sql"].strip()
                if sql.startswith("```sql"):
                    sql = sql[6:].strip()
                if sql.endswith("```"):
                    sql = sql[:-3].strip()
                result["corrected_sql"] = sql
            
            # Set defaults
            result.setdefault("confidence", 0.8)
            result.setdefault("changes_made", [])
            
            return result
            
        except Exception as e:
            logging.error(f"Failed to parse debug response: {e}")
            return {
                "success": False,
                "corrected_sql": None,
                "reasoning": f"Failed to parse debug response: {str(e)}",
                "confidence": 0.0,
                "changes_made": []
            }

if __name__ == "__main__":
    # Test the SQL debug agent
    from dotenv import load_dotenv
    from llm.llm_manager import llm_manager
    
    llm = llm_manager.get_default_llm()
    
    debug_agent = SQLDebugAgent(llm)
    
    # Test with a GROUP BY error
    test_query = "filter buildings with block ubem 3"
    test_sql = """SELECT
  building_id,
  OBJECTID,
  ANY_VALUE(uWall) AS uWall
FROM baseline
WHERE blockUBEM = 3
GROUP BY building_id;"""
    
    test_error = "Expression #2 of SELECT list is not in GROUP BY clause and contains nonaggregated column 'OBJECTID'"
    
    result = debug_agent.debug_sql(test_query, test_sql, test_error)
    print("Debug Result:", result)