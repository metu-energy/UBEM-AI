# tools/filtration_tool.py
import sys
import os

# Add parent directory (flask-server) to path so we can import prompts
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
import pandas as pd
import logging

from .sql_generator import SQLGenerator
from .database_connector import DatabaseConnector

class FiltrationTool:
    """
    A tool that takes a natural language query, converts it to SQL,
    executes it, and returns the resulting data.
    """
    def __init__(self, sql_generator: SQLGenerator, db_connector: DatabaseConnector):
        """
        Initializes the tool with an SQLGenerator and a DatabaseConnector.
        """
        self.sql_generator = sql_generator
        self.db_connector = db_connector
        
        logging.info("FiltrationTool initialized successfully.")

    def run(self, natural_language_prompt: str, context: dict = None) -> dict:
        """
        The main execution method for the tool with automatic SQL debugging.
        
        Args:
            natural_language_prompt: The user's question in plain English.
            context: Optional dictionary containing results from previous steps (e.g. analysis results).
            
        Returns:
            Dictionary containing:
                - "data": pd.DataFrame with key results
                - "sql": Final executed SQL query
                - "metadata": Dictionary with debug info and context utilization
                - "data_empty": Boolean indicating if result is empty
        """
        logging.info(f"FiltrationTool running with prompt: '{natural_language_prompt}'")
        
        # Step 1: Generate SQL with debugging support
        sql_query, debug_info = self.sql_generator.generate_sql_with_debugging(
            natural_language_prompt, self.db_connector, context=context
        )
        
        print(f"🔍 FILT DEBUG: Generated SQL: {sql_query}")
        
        # Log debugging information
        if debug_info.get("debugging_used"):
            print(f"🔧 FILT DEBUG: SQL debugging was used ({len(debug_info['attempts'])} attempts)")
            for attempt in debug_info["attempts"]:
                if not attempt["success"]:
                    print(f"🔧 FILT DEBUG: Attempt {attempt['attempt']} failed: {attempt['error']}")
                else:
                    print(f"✅ FILT DEBUG: Attempt {attempt['attempt']} succeeded")
        
        if not sql_query:
            print("❌ FILT DEBUG: SQL generation returned empty after debugging!")
            logging.error("Filtration failed because SQL generation returned empty after debugging.")
            return {
                "data": pd.DataFrame(),
                "sql": "",
                "metadata": debug_info,
                "data_empty": True,
                "success": False
            }
        
        # Step 2: Execute the final query (should work if debugging was successful)
        try:
            result_df = self.db_connector.execute_query(sql_query)
            print(f"🔍 FILT DEBUG: Final query executed successfully")
            print(f"🔍 FILT DEBUG: Result type: {type(result_df)}")
            print(f"🔍 FILT DEBUG: Result shape: {result_df.shape if hasattr(result_df, 'shape') else 'No shape'}")
            print(f"🔍 FILT DEBUG: Result columns: {list(result_df.columns) if hasattr(result_df, 'columns') else 'No columns'}")
            
            # Store debug information for analysis
            self.last_debug_info = debug_info
            self.last_sql_query = sql_query
            
            # Check context utilization (heuristic)
            context_used = False
            used_values = []
            if context and "analysis_results" in context:
                # Basic check if numbers from context appear in SQL
                import json
                context_str = str(context["analysis_results"])
                # Extract numbers from SQL that might come from context
                import re
                sql_numbers = re.findall(r'\d+\.?\d*', sql_query)
                for num in sql_numbers:
                    if len(num) > 1 and num in context_str: # Avoid matching single digits like "0" or "1"
                        context_used = True
                        used_values.append(num)
                        
            metadata = {
                "sql_query": sql_query,
                "debug_info": debug_info,
                "context_used": context_used,
                "used_context_values": list(set(used_values))
            }
            
            return {
                "data": result_df,
                "sql": sql_query,
                "metadata": metadata,
                "data_empty": result_df.empty,
                "success": True
            }
            
        except Exception as e:
            # This should rarely happen if debugging worked properly
            print(f"❌ FILT DEBUG: Final query execution failed even after debugging: {e}")
            logging.error(f"Final query execution failed: {e}")
            return {
                "data": pd.DataFrame(),
                "sql": sql_query,
                "metadata": {"error": str(e), "debug_info": debug_info},
                "data_empty": True,
                "success": False
            }
    
    def get_last_sql_query(self) -> str:
        """
        Returns the last generated SQL query.
        
        Returns:
            The last SQL query as a string, or empty string if none exists.
        """
        return getattr(self, 'last_sql_query', '')
    
    def get_last_debug_info(self) -> dict:
        """
        Returns debugging information from the last SQL generation.
        
        Returns:
            Dictionary with debugging details including attempts and success status.
        """
        return getattr(self, 'last_debug_info', {})

if __name__ == "__main__":
    # Example usage

     # Load environment variables and initialize the LLM
    from dotenv import load_dotenv
    from langchain_core.language_models.chat_models import BaseChatModel
    load_dotenv("../.env")
    import os
    if "GOOGLE_API_KEY" not in os.environ:
        api_key = os.getenv("GOOGLE_API_KEY")
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key
        else:
            raise ValueError("GOOGLE_API_KEY not found in .env file")

    llm: BaseChatModel = None # Optional if passed, but better to be explicit or handle None
    if not llm:
        raise ValueError("Failed to initialize LLM. Ensure your environment is set up correctly.")
    
    # Initialize the SQLGenerator and DatabaseConnector with appropriate configurations
    sql_gen = SQLGenerator(llm=llm)
    db_conn = DatabaseConnector(db_config={
        "host": DB_HOST,
        "user": DB_USER,
        "password": DB_PASSWORD,
        "database": DB_NAME,
        "db_type": DB_TYPE
    })

    # Create the FiltrationTool instance
    filtration_tool = FiltrationTool(sql_generator=sql_gen, db_connector=db_conn)

    # Run the tool with a sample natural language prompt
    result = filtration_tool.run("Filter buildings where Uwall > 1.0 and Uwindow > 1.8. and show their 2080 iod")
    print(result)