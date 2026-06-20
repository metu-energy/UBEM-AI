# tools/sql_generator.py
import sys
import os

# Add parent directory (flask-server) to path so we can import prompts
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage
import logging
from prompts.prompt_manager import PromptManager
from .sql_debug_agent import SQLDebugAgent

class SQLGenerator:
    """
    Uses an LLM to translate a natural language query into a SQL statement.
    """
    def __init__(self, llm: BaseChatModel):
        """
        Initializes the SQLGenerator with an LLM and SQL debugging agent.
        """
        if not llm:
            raise ValueError("LLM must be provided.")
        self.llm = llm
        self.debug_agent = SQLDebugAgent(llm)
        logging.info("SQLGenerator initialized successfully with debugging capabilities.")

    def _parse_question(self, natural_language_prompt: str) -> str:
        """
        First LLM call: Parses the user's question into a structured format.
        """
        messages = [
            SystemMessage(content=PromptManager.PARSE_QUESTION),
            HumanMessage(content=natural_language_prompt)
        ]
        try:
            response = self.llm.invoke(messages)
            logging.info("Successfully parsed question.")
            return response.content
        except Exception as e:
            logging.error(f"Error during question parsing: {e}")
            return ""  # Return empty string on failure

    def _extract_ids_from_context(self, context: dict, natural_language_prompt: str = "") -> tuple[list, list]:
        """
        Extract building_id and unit_id lists from context for WHERE clause generation.
        
        Handles multiple context formats:
        1. Direct list in context['analysis_results']['outlier_ids']
        2. Nested in context['analysis_results']['outliers_detected'][var]['outlier_ids']
        3. Stringified tool messages from LangChain (parse JSON/Python dict)
        4. Natural language prompt with appended IDs (regex fallback)
        
        Returns:
            tuple: (building_ids: List[str], unit_ids: List[str])
        """
        building_ids = []
        unit_ids = []
        
        if not context:
            # Fallback: try to extract from natural language prompt
            if natural_language_prompt and "STRICTLY FILTER FOR THESE BUILDING_ID values:" in natural_language_prompt:
                import re
                match = re.search(r"BUILDING_ID values:\s*([^.]+)", natural_language_prompt)
                if match:
                    ids_str = match.group(1).strip()
                    extracted = [id.strip() for id in ids_str.split(",") if id.strip() and id.strip() != "..."]
                    building_ids.extend(extracted)
                    print(f"🔍 SQL GEN: Extracted {len(extracted)} building_ids from prompt string")
            return building_ids, unit_ids
        
        analysis_results = context.get('analysis_results', {})
        
        if not isinstance(analysis_results, dict):
            return building_ids, unit_ids
        
        # Method 1: Direct outlier_ids list
        if 'outlier_ids' in analysis_results:
            direct_ids = analysis_results['outlier_ids']
            if isinstance(direct_ids, list):
                building_ids.extend([str(id) for id in direct_ids])
                print(f"🔍 SQL GEN: Found {len(direct_ids)} IDs in direct outlier_ids list")
        
        # Method 2: Nested outliers_detected structure
        if 'outliers_detected' in analysis_results:
            outliers_detected = analysis_results['outliers_detected']
            if isinstance(outliers_detected, dict):
                for var_name, details in outliers_detected.items():
                    if isinstance(details, dict) and 'outlier_ids' in details:
                        var_ids = details['outlier_ids']
                        if isinstance(var_ids, list) and var_ids:
                            building_ids.extend([str(id) for id in var_ids])
                            print(f"🔍 SQL GEN: Found {len(var_ids)} IDs in outliers_detected['{var_name}']")
        
        # Method 3: Parse from stringified tool messages (LangChain format)
        if 'messages' in analysis_results:
            messages = analysis_results['messages']
            if isinstance(messages, list):
                import json
                import ast
                
                for msg in messages:
                    content = None
                    
                    # Extract content from message object or dict
                    if hasattr(msg, 'content'):
                        content = msg.content
                    elif isinstance(msg, dict):
                        content = msg.get('content')
                    
                    if not content or not isinstance(content, str):
                        continue
                    
                    # Try to parse as JSON or Python dict
                    parsed_content = None
                    try:
                        parsed_content = json.loads(content)
                    except:
                        try:
                            if content.strip().startswith('{') and content.strip().endswith('}'):
                                parsed_content = ast.literal_eval(content)
                        except:
                            pass
                    
                    if parsed_content and isinstance(parsed_content, dict):
                        # Extract from nested outliers_detected
                        if 'outliers_detected' in parsed_content:
                            for var_name, details in parsed_content['outliers_detected'].items():
                                if isinstance(details, dict) and 'outlier_ids' in details:
                                    msg_ids = details['outlier_ids']
                                    if isinstance(msg_ids, list) and msg_ids:
                                        building_ids.extend([str(id) for id in msg_ids])
                                        print(f"🔍 SQL GEN: Parsed {len(msg_ids)} IDs from message for '{var_name}'")
                        
                        # Extract from direct outlier_ids
                        if 'outlier_ids' in parsed_content:
                            msg_ids = parsed_content['outlier_ids']
                            if isinstance(msg_ids, list):
                                building_ids.extend([str(id) for id in msg_ids])
                                print(f"🔍 SQL GEN: Parsed {len(msg_ids)} IDs from message")
        
        # Deduplicate while preserving order
        if building_ids:
            building_ids = list(dict.fromkeys(building_ids))
            print(f"🔍 SQL GEN: Total unique building_ids extracted: {len(building_ids)}")
        
        if unit_ids:
            unit_ids = list(dict.fromkeys(unit_ids))
            print(f"🔍 SQL GEN: Total unique unit_ids extracted: {len(unit_ids)}")
        
        return building_ids, unit_ids

    def generate_sql_with_debugging(self, natural_language_prompt: str, db_connector=None, context: dict = None) -> tuple[str, dict]:
        """
        Generates SQL with automatic debugging if execution fails.
        
        Args:
            natural_language_prompt: The user's natural language query
            db_connector: Database connector for testing SQL execution
            context: Optional dictionary containing results from previous steps
            
        Returns:
            tuple: (final_sql_query, debug_info)
        """
        logging.info("Starting SQL generation with debugging capabilities...")
        
        # Step 1: Parse the question
        parsed_columns = self._parse_question(natural_language_prompt)
        if not parsed_columns:
            logging.error("SQL generation failed because question parsing returned empty.")
            return "", {"error": "Question parsing failed"}
        
        # Step 2: Generate initial SQL
        initial_sql = self._generate_initial_sql(natural_language_prompt, parsed_columns, context)
        if not initial_sql:
            logging.error("Initial SQL generation failed.")
            return "", {"error": "Initial SQL generation failed"}
        
        debug_info = {
            "attempts": [],
            "final_success": False,
            "debugging_used": False
        }
        
        # Step 3: Test and debug if db_connector provided
        if db_connector:
            current_sql = initial_sql
            attempt = 1
            max_attempts = 3
            
            while attempt <= max_attempts:
                try:
                    # Test SQL execution
                    result = db_connector.execute_query(current_sql)
                    if result is not None and not result.empty:
                        logging.info(f"SQL successful on attempt {attempt}")
                        debug_info["final_success"] = True
                        debug_info["attempts"].append({
                            "attempt": attempt,
                            "sql": current_sql,
                            "success": True
                        })
                        return current_sql, debug_info
                    else:
                        # Empty result - not necessarily an error, but log it
                        logging.warning(f"SQL returned empty result on attempt {attempt}")
                        debug_info["final_success"] = True  # Empty result is valid
                        debug_info["attempts"].append({
                            "attempt": attempt,
                            "sql": current_sql,
                            "success": True,
                            "note": "Empty result"
                        })
                        return current_sql, debug_info
                        
                except Exception as e:
                    # SQL execution failed - use debug agent
                    logging.warning(f"SQL execution failed on attempt {attempt}: {str(e)}")
                    
                    debug_info["debugging_used"] = True
                    debug_info["attempts"].append({
                        "attempt": attempt,
                        "sql": current_sql,
                        "success": False,
                        "error": str(e)
                    })
                    
                    if attempt >= max_attempts:
                        logging.error(f"Max debug attempts ({max_attempts}) reached")
                        break
                    
                    # Use debug agent to fix SQL
                    debug_result = self.debug_agent.debug_sql(
                        natural_language_prompt, current_sql, str(e), attempt
                    )
                    
                    if debug_result["success"] and debug_result["corrected_sql"]:
                        current_sql = debug_result["corrected_sql"]
                        logging.info(f"Debug agent provided corrected SQL: {debug_result['reasoning']}")
                        debug_info["attempts"][-1]["debug_result"] = debug_result
                    else:
                        logging.error(f"Debug agent could not fix SQL: {debug_result.get('reasoning', 'Unknown error')}")
                        break
                    
                    attempt += 1
        
        # Return the last SQL attempt (might be original or debugged)
        return current_sql if 'current_sql' in locals() else initial_sql, debug_info

    def _generate_initial_sql(self, natural_language_prompt: str, parsed_columns: str, context: dict = None) -> str:
        """Generate the initial SQL query from parsed columns and context."""
        
        # Extract building/unit IDs from context for explicit WHERE clause generation
        building_ids, unit_ids = self._extract_ids_from_context(context, natural_language_prompt)
        
        # Format context with extracted IDs highlighted
        context_str = ""
        if context:
            context_str = self._format_context_for_prompt(context, building_ids, unit_ids)
        
        # Build the prompt with explicit ID filtering instructions if IDs were found
        user_content = f"User Query: {natural_language_prompt}\n\n"
        user_content += f"Parsed Columns/Filters:\n{parsed_columns}\n\n"
        
        if building_ids or unit_ids:
            user_content += "="*50 + "\n"
            user_content += "CRITICAL FILTERING REQUIREMENT:\n"
            if building_ids:
                ids_str = "', '".join(building_ids[:100])  # Limit to prevent token overflow
                user_content += f"You MUST filter results to ONLY these building_id values:\n"
                user_content += f"building_id IN ('{ids_str}')\n"
                if len(building_ids) > 100:
                    user_content += f"(showing first 100 of {len(building_ids)} IDs)\n"
                print(f"🔍 SQL GEN: Instructing LLM to filter by {len(building_ids)} building_ids")
            if unit_ids:
                ids_str = "', '".join(unit_ids[:100])
                user_content += f"You MUST filter results to ONLY these unit_id values:\n"
                user_content += f"unit_id IN ('{ids_str}')\n"
                if len(unit_ids) > 100:
                    user_content += f"(showing first 100 of {len(unit_ids)} IDs)\n"
                print(f"🔍 SQL GEN: Instructing LLM to filter by {len(unit_ids)} unit_ids")
            user_content += "="*50 + "\n\n"
        
        user_content += f"CONTEXT DATA (Use values from here if relevant):\n{context_str}"
            
        messages = [
            SystemMessage(content=PromptManager.GENERATE_SQL),
            HumanMessage(content=user_content)
        ]
        try:
            response = self.llm.invoke(messages)
            sql_query = response.content
            logging.info(f"Successfully generated initial SQL query.")
            
            # Clean the query string
            clean_query = sql_query.strip()
            if clean_query.startswith("```sql"):
                clean_query = clean_query[6:].lstrip()
            if clean_query.endswith("```"):
                clean_query = clean_query[:-3].rstrip()
            return clean_query
        except Exception as e:
            logging.error(f"Error during initial SQL generation: {e}")
            return ""

    def _format_context_for_prompt(self, context: dict, building_ids: list = None, unit_ids: list = None) -> str:
        """Format context dictionary into a readable string for the LLM"""
        if not context:
            return "No context available."
            
        parts = []
        
        # Highlight extracted IDs at the top for visibility
        if building_ids or unit_ids:
            parts.append("EXTRACTED FILTER IDENTIFIERS:")
            if building_ids:
                parts.append(f"  - Found {len(building_ids)} building_id values to filter by")
            if unit_ids:
                parts.append(f"  - Found {len(unit_ids)} unit_id values to filter by")
            parts.append("")
        
        # Format analysis results (statistics, outliers)
        if "analysis_results" in context:
            parts.append("ADDITIONAL ANALYSIS CONTEXT:")
            # We don't know the exact structure but we can dump it nicely
            import json
            try:
                # Try to keep it readable but compact
                analysis_str = json.dumps(context["analysis_results"], indent=2, default=str)
                # Truncate if too long (arbitrary limit to avoid context overflow)
                if len(analysis_str) > 2000:
                    analysis_str = analysis_str[:2000] + "... (truncated)"
                parts.append(analysis_str)
            except:
                parts.append(str(context["analysis_results"]))
        
        # Format last result if it's not a dataframe (e.g. text or simple data)
        # If it's a dataframe, we might want to describe it rather than dump it
        
        return "\n".join(parts)

if __name__ == "__main__":
    # Example usage with proper Gemini API setup
    from dotenv import load_dotenv
    from llm.llm_manager import llm_manager
    
    # Initialize with gemini model via manager
    llm = llm_manager.get_default_llm()
    
    if not llm:
        raise ValueError("Failed to initialize LLM. Ensure your environment is set up correctly.")
    
    sql_generator = SQLGenerator(llm)
    natural_language_query = "Filter buildings where Uwall > 1.0 or Uwindow > 1.8."
    sql_query = sql_generator.generate_sql_with_debugging(natural_language_query)
    print("Generated SQL Query:", sql_query)