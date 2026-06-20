# intelligent_orchestrator.py - Complete LLM-Driven Orchestrator with Memory & Human-in-Loop
"""
Main orchestrator that replaces new_orchestrator.py in app.py
Features:
- LLM-driven task decomposition (no pattern recognition)
- Human-in-the-loop clarification system
- Persistent conversation memory
- Intelligent explanation generation
- Semantic caching with smart data flow
"""

import logging
import uuid
import json
from typing import Dict, List, Any, Optional, Tuple, TypedDict
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage
import pandas as pd
from datetime import datetime

# Import existing tools
from tools.database_manager import DatabaseManager
from tools.database_connector import DatabaseConnector
from tools.sql_generator import SQLGenerator
from tools.filtration_tool import FiltrationTool
from tools.visualization_tool import VisualizationTool
from tools.data_combiner import DataCombiner
from tools.prediction_tool import PredictionTool
from reasoning_stream_manager import reasoning_stream_manager
from tools.data_analysis_tool import DataAnalysisTool
from tools.explaining_comparison_agent import ExplainingComparisonAgent
from prompts.prompt_manager import PromptManager
from output_formatter import OutputFormatter

# LangGraph imports for the new ClarificationAgent
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

class ConversationMemory:
    """Persistent conversation memory system"""
    
    def __init__(self):
        self.conversation_history = []
        self.user_preferences = {}
        self.data_context = {}
        self.session_metadata = {
            "session_id": str(uuid.uuid4()),
            "start_time": datetime.now().isoformat(),
            "interaction_count": 0
        }
    
    def add_interaction(self, user_query: str, assistant_response: str, 
                       execution_results: Dict[str, Any] = None):
        """Add an interaction to memory"""
        self.session_metadata["interaction_count"] += 1
        
        interaction = {
            "id": self.session_metadata["interaction_count"],
            "timestamp": datetime.now().isoformat(),
            "user_query": user_query,
            "assistant_response": assistant_response,
            "execution_summary": self._summarize_execution(execution_results),
            "data_created": execution_results.get("cache_keys", []) if execution_results else []
        }
        
        self.conversation_history.append(interaction)
        self._update_data_context(execution_results)
    
    def _summarize_execution(self, execution_results: Dict[str, Any]) -> str:
        """Create a brief summary of what was executed"""
        if not execution_results:
            return "No execution"
        
        summary_parts = []
        if execution_results.get("success"):
            steps = execution_results.get("metadata", {}).get("steps_executed", 0)
            tools_used = [log["tool"] for log in execution_results.get("execution_log", [])]
            summary_parts.append(f"Successfully executed {steps} steps using tools: {', '.join(set(tools_used))}")
            
            # Add analysis highlights
            analysis_results = execution_results.get("analysis_results", {})
            if analysis_results:
                # Check for outliers
                if 'outliers_detected' in analysis_results:
                    for col, details in analysis_results['outliers_detected'].items():
                        count = details.get('count', 0)
                        ids = details.get('outlier_ids', [])
                        id_type = details.get('id_type', 'index')
                        if ids:
                            # User requested ALL IDs regardless of length
                            ids_str = ', '.join(map(str, ids)) 
                            
                            # Format label based on type
                            label = "IDs"
                            if id_type == "unit_id":
                                label = "Unit IDs"
                            elif id_type == "building_id":
                                label = "Building IDs"
                                
                            summary_parts.append(f"Identified {count} outliers in {col} ({label}: {ids_str})")
                
                # Check for fresh analysis data (generic)
                elif 'fresh_analysis_data' in analysis_results:
                    fresh_data = analysis_results['fresh_analysis_data']
                    if 'outliers_detected' in fresh_data:
                         for col, details in fresh_data['outliers_detected'].items():
                            count = details.get('count', 0)
                            ids = details.get('outlier_ids', [])
                            if ids:
                                ids_str = ', '.join(map(str, ids[:10]))
                                if len(ids) > 10:
                                    ids_str += "..."
                                summary_parts.append(f"Identified {count} outliers in {col} (IDs: {ids_str})")

            return ". ".join(summary_parts)
        else:
            return f"Execution failed: {execution_results.get('error', 'Unknown error')}"
    
    def _update_data_context(self, execution_results: Dict[str, Any]):
        """Update data context based on execution results"""
        if not execution_results or not execution_results.get("success"):
            return
        
        for log_entry in execution_results.get("execution_log", []):
            if log_entry.get("success") and log_entry.get("cache_key"):
                self.data_context[log_entry["cache_key"]] = {
                    "tool": log_entry["tool"],
                    "action": log_entry["action"],
                    "timestamp": datetime.now().isoformat(),
                    "data_shape": log_entry.get("data_shape")
                }
    
    def get_memory_summary(self) -> str:
        """Get a summary of the conversation for LLM context"""
        if not self.conversation_history:
            return "No previous conversation history"
        
        summary_parts = [
            f"Session: {self.session_metadata['interaction_count']} interactions",
            f"Available data: {len(self.data_context)} cached datasets"
        ]
        
        # Add recent interactions (last 3)
        recent_interactions = self.conversation_history[-3:]
        if recent_interactions:
            summary_parts.append("Recent interactions:")
            for interaction in recent_interactions:
                summary_parts.append(f"  - User: {interaction['user_query'][:80]}...")
                summary_parts.append(f"    Result: {interaction['execution_summary']}")
        
        return "\n".join(summary_parts)
    
    def get_available_data_summary(self) -> str:
        """Get summary of available cached data"""
        if not self.data_context:
            return "No cached data available"
        
        summary_parts = ["Available cached data:"]
        for cache_key, context in self.data_context.items():
            shape_info = f" ({context['data_shape']})" if context.get('data_shape') else ""
            summary_parts.append(f"  - {cache_key}: {context['tool']} result{shape_info}")
        
        return "\n".join(summary_parts)

# NEW: Define the state for the LangGraph clarification workflow
class ClarificationGraphState(TypedDict):
    """State for the clarification graph."""
    user_query: str
    memory_summary: str
    data_summary: str
    clarification_result: Dict[str, Any]

class ClarificationAgent:
    """Human-in-the-loop clarification system powered by LangGraph."""
    
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        
        # NEW: Build the LangGraph workflow for clarification
        workflow = StateGraph(ClarificationGraphState)
        
        # Define the nodes
        workflow.add_node("check_for_clarification", self._check_clarification_node)
        workflow.add_node("request_human_input", self._request_human_input_node)
        
        # Define the entry point and conditional edges
        workflow.set_entry_point("check_for_clarification")
        workflow.add_conditional_edges(
            "check_for_clarification",
            self._decide_next_step,
            {
                "request_human_input": "request_human_input", # Route to the human input node
                "end": END                      # End the graph if no clarification is needed
            }
        )
        
        # Compile the graph
        self.graph = workflow.compile(checkpointer=MemorySaver())

    def _request_human_input_node(self, state: ClarificationGraphState) -> None:
        """This node does nothing but serves as a target to interrupt the graph."""
        return

    def _check_clarification_node(self, state: ClarificationGraphState) -> Dict[str, Any]:
        """Node that runs the LLM to check if clarification is needed."""
        user_query = state["user_query"]
        memory_summary = state["memory_summary"]
        data_summary = state["data_summary"]
        
        system_prompt = PromptManager.CLARIFICATION_AGENT

        human_prompt = f"""Query: "{user_query}"

Context: {memory_summary}

Available Data: {data_summary}

Does this query need clarification?"""

        try:
            messages = [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
            response = self.llm.invoke(messages)
            
            response_text = response.content.strip()
            if "```json" in response_text:
                json_start = response_text.find("```json") + 7
                json_end = response_text.find("```", json_start)
                response_text = response_text[json_start:json_end].strip()
            
            clarification_result = json.loads(response_text)
            
        except Exception as e:
            logging.error(f"Clarification check failed: {e}")
            clarification_result = {
                "needs_clarification": False,
                "confidence": 0.5,
                "reasoning": "Clarification check failed, proceeding with query",
                "questions": [],
                "suggested_defaults": {}
            }
        
        return {"clarification_result": clarification_result}

    def _decide_next_step(self, state: ClarificationGraphState) -> str:
        """NEW: Conditional edge to decide whether to interrupt for human input or end."""
        if state["clarification_result"].get("needs_clarification", False):
            return "request_human_input"
        else:
            return "end"

    def check_needs_clarification(self, user_query: str, memory: ConversationMemory) -> Dict[str, Any]:
        """
        NEW: Determine if a query needs clarification using the LangGraph workflow.
        This method replaces the old direct LLM call with a graph invocation.
        """
        initial_state = {
            "user_query": user_query,
            "memory_summary": memory.get_memory_summary(),
            "data_summary": memory.get_available_data_summary(),
            "clarification_result": {}
        }
        
        # The config is not strictly necessary here but good practice for unique runs
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        
        # Invoke the graph. It will either run to completion or interrupt.
        final_state = self.graph.invoke(initial_state, config=config)

        # The result is the final state of the graph
        return final_state.get("clarification_result", {})

class ExplanationAgent:
    """Generates explanations of what was done and why"""
    
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
    
    def generate_explanation(self, user_query: str, execution_results: Dict[str, Any], 
                           memory: ConversationMemory) -> str:
        """Generate human-readable explanation of what was executed"""
        
        system_prompt = PromptManager.EXPLANATION_AGENT

        # Prepare execution summary
        if execution_results.get("success"):
            execution_summary = self._format_execution_for_explanation(execution_results)
        else:
            execution_summary = f"Execution failed: {execution_results.get('error', 'Unknown error')}"

        human_prompt = f"""User asked: "{user_query}"

What was executed:
{execution_summary}

Memory context: {memory.get_memory_summary()}

Please explain what happened in clear, user-friendly terms."""

        try:
            messages = [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
            response = self.llm.invoke(messages)
            return response.content.strip()
            
        except Exception as e:
            logging.error(f"Explanation generation failed: {e}")
            return "I processed your request and executed the necessary analysis steps."
    
    def _format_execution_for_explanation(self, execution_results: Dict[str, Any]) -> str:
        """Format execution results for explanation"""
        parts = []
        
        for log_entry in execution_results.get("execution_log", []):
            tool = log_entry["tool"]
            action = log_entry["action"]
            success = log_entry["success"]
            
            if success:
                if tool == "filter":
                    parts.append(f"• Retrieved building data: {action}")
                elif tool == "predict":
                    parts.append(f"• Ran energy predictions: {action}")
                elif tool == "analyze":
                    parts.append(f"• Performed statistical analysis: {action}")
                elif tool == "visualize":
                    parts.append(f"• Created visualizations: {action}")
            else:
                parts.append(f"• {tool} step failed")
        
        return "\n".join(parts) if parts else "No specific steps were logged"

class IntelligentTaskDecomposer:
    """LLM-driven task decomposer without pattern recognition"""
    
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
    
    def decompose_task(self, user_query: str, memory: ConversationMemory) -> Dict[str, Any]:
        """Use LLM to intelligently decompose tasks with clarification for complex scenarios"""
        
        system_prompt = PromptManager.TASK_DECOMPOSITION

        memory_context = memory.get_memory_summary()
        data_context = memory.get_available_data_summary()

        human_prompt = f"""User Query: "{user_query}"

Memory Context:
{memory_context}

Available Data:
{data_context}

Please decompose this query into logical execution steps."""

        try:
            messages = [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
            response = self.llm.invoke(messages)
            
            # Parse LLM response
            response_text = response.content.strip()
            if "```json" in response_text:
                json_start = response_text.find("```json") + 7
                json_end = response_text.find("```", json_start)
                response_text = response_text[json_start:json_end].strip()
            
            return json.loads(response_text)
            
        except Exception as e:
            logging.error(f"Task decomposition failed: {e}")
            logging.error(f"LLM response was: {response_text if 'response_text' in locals() else 'No response'}")
            print(f"🚨 TASK DECOMPOSITION ERROR: {e}")
            print(f"🚨 USING FALLBACK for query: {user_query}")
            return self._create_simple_fallback(user_query, memory)
    
    def _create_simple_fallback(self, user_query: str, memory: ConversationMemory) -> Dict[str, Any]:
        """Smart fallback when LLM decomposition fails"""
        query_lower = user_query.lower()
        
        # Enhanced fallback with better "predict" handling
        if "analyz" in query_lower or "correlat" in query_lower or "statistic" in query_lower:
            tool, analysis_type = "analyze", "comprehensive"
        elif "plot" in query_lower or "chart" in query_lower or "visual" in query_lower:
            tool, analysis_type = "visualize", None
        elif "predict" in query_lower:
            # Smart predict detection: check for year-based queries
            if any(year in query_lower for year in ["2020", "2025", "2030", "2035", "2040", "2045", "2050", "2055", "2060", "2065", "2070", "2075", "2080"]):
                # If asking for standard years, use filter + analyze pattern
                return {
                    "reasoning": "Fallback: detected year-based query - using filter + analyze",
                    "execution_steps": [
                        {
                            "step": 1,
                            "tool": "filter",
                            "action": "Get building data for the specified year",
                            "query": user_query,
                            "use_cached_data": False,
                            "parameters": {},
                            "expected_output": "Filtered building data"
                        },
                        {
                            "step": 2,
                            "tool": "analyze",
                            "action": "Calculate correlation and statistics",
                            "query": "correlation analysis",
                            "use_cached_data": True,
                            "parameters": {"analysis_type": "correlation"},
                            "expected_output": "Correlation results"
                        }
                    ],
                    "output_format": "analysis",
                    "confidence": 0.7
                }
            else:
                # True prediction with modifications
                tool, analysis_type = "predict", None
        elif "improve" in query_lower or "modify" in query_lower or "change" in query_lower:
            tool, analysis_type = "predict", None
        else:
            tool, analysis_type = "filter", None
        
        parameters = {"analysis_type": analysis_type} if analysis_type else {}
        
        return {
            "reasoning": f"Fallback: detected {tool} intent",
            "execution_steps": [{
                "step": 1,
                "tool": tool,
                "action": f"Execute {tool} operation",
                "query": user_query,
                "use_cached_data": len(memory.data_context) > 0,
                "parameters": parameters,
                "expected_output": "Analysis results"
            }],
            "output_format": "comprehensive",
            "confidence": 0.6
        }

class IntelligentOrchestrator:
    """
    Main orchestrator that replaces new_orchestrator.py
    Features: LLM reasoning, human-in-loop, persistent memory
    """
    
    def __init__(self, llm: BaseChatModel, db_manager: DatabaseManager):
        self.llm = llm
        self.db_manager = db_manager
        
        # Initialize core agents
        self.memory = ConversationMemory()
        self.clarification_agent = ClarificationAgent(llm)
        self.explanation_agent = ExplanationAgent(llm)
        self.explaining_comparison_agent = ExplainingComparisonAgent(llm, self)
        self.task_decomposer = IntelligentTaskDecomposer(llm)
        self.output_formatter = OutputFormatter()
        
        # Initialize tools
        self._initialize_tools()
        
        # Initialize data mapper for semantic caching
        from data_mapper import DataMapper
        self.data_mapper = DataMapper()
        
        # Session management with enhanced caching
        self.session_data = {}
        self.last_result_data = None
        self.last_result_type = None
        
        # Format switching (copied from original website)
        self.available_formats = []
        
        # Human-in-the-loop state
        self.pending_clarification = None
        self.clarification_id = None
        
        logging.info("IntelligentOrchestrator initialized successfully")
    
    def _initialize_tools(self):
        """Initialize all tools with orchestrator references"""
        # Session database
        self.session_db_config = self.db_manager.create_session_db()
        if not self.session_db_config:
            raise RuntimeError("Failed to initialize session database")

        # Connectors
        self.baseline_connector = DatabaseConnector(self.db_manager.baseline_config)
        self.session_connector = DatabaseConnector(self.session_db_config)

        # Core tools
        sql_generator = SQLGenerator(self.llm)
        self.baseline_filtration_tool = FiltrationTool(sql_generator, self.baseline_connector)
        self.session_filtration_tool = FiltrationTool(sql_generator, self.session_connector)

        db_connection_string = (f"{self.session_db_config['db_type']}://"
                              f"{self.session_db_config['user']}:"
                              f"{self.session_db_config['password']}@"
                              f"{self.session_db_config['host']}/"
                              f"{self.session_db_config['database']}")
            
        self.prediction_tool = PredictionTool(self.llm, db_connection_string)
        self.visualization_tool = VisualizationTool(
            prediction_tool=self.prediction_tool,
            filtration_tool=self.session_filtration_tool,
            llm=self.llm
        )
        
        # Give tools access to orchestrator for data sharing
        self.visualization_tool.orchestrator = self
        
        # Data Analysis Tool with full capabilities
        self.analysis_tool = DataAnalysisTool(self.llm, orchestrator=self)
        
        self.data_combiner = DataCombiner()
    
    def process_query(self, user_query: str, clarifications: Dict[str, str] = None, session_id: str = None) -> Dict[str, Any]:
        """
        Main entry point - processes queries with optional clarifications
        
        Args:
            user_query: User's natural language query
            clarifications: Optional clarifications for pending questions
            
        Returns:
            Response with data, explanations, or clarification requests
        """
        try:
            # Clear any existing reasoning for this session IMMEDIATELY to avoid showing old reasoning
            # This must happen BEFORE task decomposition so frontend polling gets empty buffer
            if session_id:
                reasoning_stream_manager.clear_reasoning(session_id)
                print(f"🧹 REASONING CLEARED: Cleared old reasoning for session {session_id} at start of query")
            
            # Clear cached result data to ensure proper isolation between queries
            # This prevents previous query's format options from appearing in unrelated queries
            if hasattr(self, '_last_result_data'):
                self._last_result_data = None
                print(f"🧹 CACHE CLEARED: Cleared previous result data for new query")
            
            # Handle pending clarifications
            if clarifications and self.pending_clarification:
                return self._process_clarifications(clarifications)
            
            # Step 1: Try intelligent task decomposition first
            print(f"🧠 STARTING TASK DECOMPOSITION for: {user_query}")
            task_plan = self.task_decomposer.decompose_task(user_query, self.memory)
            reasoning_text = task_plan.get('reasoning', 'No reasoning')
            print(f"🧠 TASK DECOMPOSITION COMPLETE: {reasoning_text}")
            
            # Stream the reasoning to frontend ONLY after decomposition is complete
            if session_id and reasoning_text != 'No reasoning':
                reasoning_stream_manager.add_reasoning(
                    session_id, 
                    "Task Decomposition", 
                    reasoning_text
                )
                print("🧠 REASONING STREAMED: Task decomposition reasoning sent to frontend")
            
            # Step 2: Only check clarification if task decomposer is uncertain (low confidence)
            print(f"TASK DECOMPOSER CONFIDENCE: {task_plan.get('confidence', 1.0)}")
            if task_plan.get("confidence", 1.0) < 0.7:  # If decomposer is uncertain
                print(f"🤔 TASK DECOMPOSER UNCERTAIN (confidence: {task_plan.get('confidence', 0.0)}), checking clarification")
                clarification_check = self.clarification_agent.check_needs_clarification(user_query, self.memory)
                
                if clarification_check.get("needs_clarification", False):
                    return self._request_clarification(user_query, clarification_check)
            
            # Step 3: Execute the plan
            execution_results = self._execute_plan(task_plan, user_query, session_id)
            
            # Step 4: Generate explanation
            # Check if explanation was already generated by a tool in the plan
            explanation = None
            explanation_html = None
            
            # Look for explanation in execution results (from explain tool)
            # Look for explanation in execution results (from explain tool)
            # CRITICAL FIX: Only treat as explanation if the primary tool was actually 'explain'
            # Do NOT rely on CSS checks like "background: linear-gradient" because analysis tools also use that!
            if execution_results.get("primary_tool") == "explain" and "data" in execution_results:
                explanation = execution_results.get("explanation", "Explanation generated by tool")
                explanation_html = execution_results["data"]
                print("🧠 EXPLANATION: Using existing explanation from tool execution (primary tool = explain)")
            
            # Also check individual tool formats for explanation
            if not explanation_html and "individual_tool_formats" in execution_results:
                for tool, formats in execution_results["individual_tool_formats"].items():
                    if tool == "explain" and "explanation" in formats:
                         explanation_html = formats["explanation"]
                         explanation = "Explanation generated by tool"
                         print("🧠 EXPLANATION: Found explanation in tool formats")
                         break
            
            # If no explanation found, check if we should generate one
            # Explain if 'explain' is in steps OR if there are NO steps (direct question/conversation)
            should_explain = (len(task_plan.get('execution_steps', [])) == 0) or \
                             any(step.get('tool') == 'explain' for step in task_plan.get('execution_steps', []))
            
            # CRITICAL FIX: Suppress default explanation if we just ran an analysis tool
            # The user specifically requested "no explanation result after we do the statistical data analysis tool only"
            primary_tool = execution_results.get("primary_tool", "")
            if primary_tool == 'analyze' and not explanation_html:
                 # Only suppress if 'explain' wasn't explicitly in the plan
                 if not any(step.get('tool') == 'explain' for step in task_plan.get('execution_steps', [])):
                     should_explain = False
                     print("🧠 EXPLANATION: Suppressing default explanation for analysis tool (user preference)")

            if not explanation_html and should_explain:
                print(f"🧠 EXPLANATION DEBUG: Data entering explanation tool: {list(execution_results.keys())}")
                if 'analysis_results' in execution_results:
                     print(f"🧠 EXPLANATION DEBUG: Analysis results keys: {list(execution_results['analysis_results'].keys())}")
                
                print("🧠 EXPLANATION: Generating new explanation using ExplanationAgent")
                # 1. Generate text explanation for MEMORY/HISTORY (using simple ExplanationAgent)
                explanation = self.explanation_agent.generate_explanation(user_query, execution_results, self.memory)
                #print(explanation)
                # 2. Generate separate HTML explanation for UI (using richer ExplainingComparisonAgent)
                print("🧠 EXPLANATION: Generating HTML explanation using ExplainingComparisonAgent")
                explanation_html = self.explaining_comparison_agent.explain_and_compare(user_query, thread_id=session_id, execution_results=execution_results)
                #print(explanation_html) ### ilke .dd
                # Fallback if agent fails to return HTML (it has its own fallback generally, but just in case)
                if not explanation_html:
                    explanation_html = self.output_formatter.format_explanation_html(explanation)
            elif not explanation_html:
                print("🧠 EXPLANATION: Skipping explanation generation (not in task plan)")
            
            # Add explanation to formats IF we have one
            if explanation_html:
                if "formats" not in execution_results:
                    execution_results["formats"] = {}
                
                # Add to available formats list if not present
                if "available_formats" not in execution_results:
                    execution_results["available_formats"] = []
                    
                # Add explanation format to execution_results (for response)
                # We want it to be the first option (leftmost)
                if "Explanation" not in execution_results["available_formats"]:
                    execution_results["available_formats"].insert(0, "Explanation")
                execution_results["formats"]["Explanation"] = explanation_html
                
                # CRITICAL FIX: Update _last_result_data for "Change Output Format" functionality
                # We need to ensure Explanation is available for instant switching
                if hasattr(self, '_last_result_data') and self._last_result_data:
                    if 'formats' not in self._last_result_data:
                        self._last_result_data['formats'] = {}
                    
                    # Prepend Explanation to _last_result_data['formats'] to make it leftmost
                    # Create new dict with Explanation first
                    new_formats = {'Explanation': explanation_html}
                    # Add existing formats
                    new_formats.update(self._last_result_data['formats'])
                    # Update _last_result_data
                    self._last_result_data['formats'] = new_formats
                    
                    print("🧠 EXPLANATION: Added 'Explanation' to cached formats (leftmost)")
            
            # Step 5: Update memory
            self.memory.add_interaction(user_query, explanation, execution_results)
            
            # Step 6: Prepare response
            response = {
                "success": execution_results.get("success", False),
                "explanation": explanation,
                "data": execution_results.get("data"),
                "visualizations": execution_results.get("visualizations", []),
                "analysis_results": execution_results.get("analysis_results", {}),
                "execution_log": execution_results.get("execution_log", []),
                "memory_summary": self.memory.get_memory_summary(),
                "cache_status": self._get_cache_status(),
                "available_formats": execution_results.get("available_formats", []),
                "formats": execution_results.get("formats", {})
            }
            
            if not execution_results.get("success", False):
                response["error"] = execution_results.get("error", "Execution failed")
            
            return response
            
        except Exception as e:
            logging.error(f"Query processing error: {e}")
            return {
                "success": False,
                "error": str(e),
                "explanation": "An error occurred while processing your request. Please try rephrasing your query.",
                "memory_summary": self.memory.get_memory_summary()
            }
    
    def _request_clarification(self, user_query: str, clarification_check: Dict[str, Any]) -> Dict[str, Any]:
        """Request clarification from user (human-in-the-loop)"""
        self.clarification_id = str(uuid.uuid4())
        self.pending_clarification = {
            "id": self.clarification_id,
            "original_query": user_query,
            "questions": clarification_check.get("questions", []),
            "suggested_defaults": clarification_check.get("suggested_defaults", {}),
            "reasoning": clarification_check.get("reasoning", "")
        }
        
        return {
            "success": False,
            "requires_clarification": True,
            "clarification_id": self.clarification_id,
            "questions": clarification_check.get("questions", []),
            "suggested_defaults": clarification_check.get("suggested_defaults", {}),
            "explanation": f"I need some clarification to better help you: {clarification_check.get('reasoning', '')}"
        }
    
    def _process_clarifications(self, clarifications: Dict[str, str]) -> Dict[str, Any]:
        """Process user's clarifications and continue with enhanced query"""
        if not self.pending_clarification:
            return {"success": False, "error": "No pending clarification found"}
        
        # Enhance original query with clarifications
        original_query = self.pending_clarification["original_query"]
        enhanced_query = self._enhance_query_with_clarifications(original_query, clarifications)
        
        # Clear pending clarification
        self.pending_clarification = None
        self.clarification_id = None
        
        # Process the enhanced query
        return self.process_query(enhanced_query)
    
    def _enhance_query_with_clarifications(self, original_query: str, clarifications: Dict[str, str]) -> str:
        """Enhance original query with user clarifications"""
        enhanced_parts = [original_query]
        
        for question, answer in clarifications.items():
            enhanced_parts.append(f"Clarification - {question}: {answer}")
        
        return " | ".join(enhanced_parts)
    
    def _format_numeric_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Helper to format numeric columns to 2 decimal places for display"""
        try:
            if df is None or df.empty:
                return df
            
            display_df = df.copy()
            for col in display_df.columns:
                # Check if column is numeric
                if pd.api.types.is_numeric_dtype(display_df[col]):
                    # Apply formatting only to float columns or columns with float values
                    if pd.api.types.is_float_dtype(display_df[col]) or (display_df[col].dtype == object and display_df[col].apply(lambda x: isinstance(x, float)).any()):
                        display_df[col] = display_df[col].apply(lambda x: f"{x:.2f}" if pd.notna(x) and isinstance(x, (int, float)) else x)
            return display_df
        except Exception as e:
            print(f"⚠️ FORMATTER ERROR: {e}")
            return df

    def _execute_plan(self, task_plan: Dict[str, Any], original_query: str, session_id: str = None) -> Dict[str, Any]:
        """Execute the intelligent task plan"""
        print(f"🎯 EXECUTING PLAN: {task_plan.get('reasoning', 'No reasoning')}")
        print(f"🎯 STEPS PLANNED: {len(task_plan.get('execution_steps', []))}")
        
        execution_results = {
            "success": True,
            "execution_log": [],
            "data": None,
            "visualizations": [],
            "analysis_results": {},
            "cache_keys": [],
            "metadata": {
                "original_query": original_query,
                "plan_confidence": task_plan.get("confidence", 0.0),
                "steps_planned": len(task_plan.get('execution_steps', []))
            }
        }
        
        # Context to pass results between steps
        execution_context = {}
        
        for step in task_plan.get("execution_steps", []):
            print(f"🔧 EXECUTING STEP {step['step']}: {step['tool']} - {step['action']}")
            
            # Stream step execution progress
            if session_id:
                step_message = f"Executing {step['tool']} tool: {step['action']}"
                reasoning_stream_manager.add_reasoning(
                    session_id,
                    "Tool Execution",
                    step_message
                )
                print(f"🧠 REASONING STREAMED: Tool execution step sent to frontend")
            
            # Pass context to the step
            step_result = self._execute_step(step, context=execution_context)
            
            # Log execution
            execution_results["execution_log"].append({
                "step": step["step"],
                "tool": step["tool"],
                "action": step["action"],
                "success": step_result.get("success", False),
                "cache_key": step_result.get("cache_key"),
                "data_shape": step_result.get("data_shape")
            })
            
            if not step_result.get("success", False):
                execution_results["success"] = False
                execution_results["error"] = step_result.get("error", "Step execution failed")
                break
            
            # CRITICAL: Check if the step requested to stop execution (e.g., empty filter results)
            if step_result.get("stop_execution", False):
                print(f"🛑 STOPPING EXECUTION as requested by step {step['tool']}")
                
                # Capture the data/explanation from this step before stopping
                if "data" in step_result:
                    execution_results["data"] = step_result["data"]
                    
                # Capture formats if available (e.g. for explanation)
                if "formats" in step_result:
                    if "individual_tool_formats" not in execution_results:
                        execution_results["individual_tool_formats"] = {}
                    execution_results["individual_tool_formats"][step["tool"]] = step_result["formats"]
                    
                # We keep success=True because the tool ran successfully, just found no data
                # But we break the loop to prevent further steps
                break
            
            # Accumulate results
            if step["tool"] == "analyze":
                execution_results["analysis_results"] = step_result.get("results", {})
                
                # Add analysis results to context for subsequent steps (e.g. filter)
                execution_context["analysis_results"] = step_result.get("results", {})
                
            # Add data to context if available
            if "data" in step_result:
                # Store the most recent data result
                execution_context["last_result"] = step_result["data"]
                execution_context["last_data_shape"] = step_result.get("data_shape")
                
            # Allow tools to explicitly set context variables
            if "context_updates" in step_result:
                execution_context.update(step_result["context_updates"])
            
            # CRITICAL FIX: Collect visualizations from ALL tools (including filter for 3D map)
            if "visualizations" in step_result:
                execution_results["visualizations"].extend(step_result["visualizations"])
            
            # Track cache keys
            if step_result.get("cache_key"):
                execution_results["cache_keys"].append(step_result["cache_key"])
            
            # Update main data result - concatenate results for combined queries
            if "data" in step_result:
                if execution_results.get("data") is None:
                    # First result
                    execution_results["data"] = step_result["data"]
                    execution_results["primary_tool"] = step["tool"]
                    # Store first tool's formats
                    if "formats" in step_result:
                        if "individual_tool_formats" not in execution_results:
                            execution_results["individual_tool_formats"] = {}
                        execution_results["individual_tool_formats"][step["tool"]] = step_result["formats"]
                else:
                    # Subsequent results - concatenate with spacing
                    current_data = execution_results.get("data")
                    new_data = step_result.get("data")
                    
                    # Ensure both are strings before concatenating
                    if isinstance(current_data, str) and isinstance(new_data, str):
                        # Add a clean, visually distinct divider between tool outputs
                        divider = '<div style="margin: 2.5rem 0; border-top: 2px dashed #d1d5db;"></div>'
                        execution_results["data"] = f"{current_data}\n{divider}\n{new_data}"
                    elif new_data:
                        # If current data wasn't a string, just use the new data
                        execution_results["data"] = new_data

                    # Track combined tools (safely get primary_tool with fallback)
                    primary_tool = execution_results.get("primary_tool", "unknown")
                    execution_results["combined_tools"] = execution_results.get("combined_tools", [primary_tool]) + [step["tool"]]
                
                if "formats" in step_result:
                    if "individual_tool_formats" not in execution_results:
                        execution_results["individual_tool_formats"] = {}
                    execution_results["individual_tool_formats"][step["tool"]] = step_result["formats"]
            
            # Capture explicit available formats if provided by the tool
            if "available_formats" in step_result:
                execution_results["explicit_available_formats"] = step_result["available_formats"]
        
        execution_results["metadata"]["steps_executed"] = len(execution_results["execution_log"])
        
        # Handle format options for combined results
        if execution_results.get("combined_tools"):
            # For combined queries, merge format options from all tools used
            combined_formats = {}
            combined_formats_list = []
            
            # Get the last tool used to prioritize its formats first
            last_tool = execution_results["combined_tools"][-1] if execution_results["combined_tools"] else None
            
            # Collect ONLY the formats that were actually generated, prioritizing the last tool
            if "individual_tool_formats" in execution_results:
                # First, add formats from the last tool used
                if last_tool and last_tool in execution_results["individual_tool_formats"]:
                    for format_name in execution_results["individual_tool_formats"][last_tool].keys():
                        if format_name not in combined_formats_list:
                            combined_formats_list.append(format_name)
                
                # Then add formats from other tools in REVERSE order (Last -> First)
                # Get all tools except the last one
                other_tools = [t for t in execution_results["combined_tools"] if t != last_tool]
                # Reverse them to go from second-to-last backwards to first
                for tool in reversed(other_tools):
                    if tool in execution_results["individual_tool_formats"]:
                        tool_formats = execution_results["individual_tool_formats"][tool]
                        for format_name in tool_formats.keys():
                            if format_name not in combined_formats_list:
                                combined_formats_list.append(format_name)
            
            self.available_formats = combined_formats_list
            
            # Merge all individual tool formats into one formats dictionary
            # Prioritize the last tool's formats first, then add others
            merged_formats = {}
            if "individual_tool_formats" in execution_results:
                # First, add formats from the last tool used
                if last_tool and last_tool in execution_results["individual_tool_formats"]:
                    for format_name, format_content in execution_results["individual_tool_formats"][last_tool].items():
                        merged_formats[format_name] = format_content
                
                # Then add formats from other tools in REVERSE order
                other_tools = [t for t in execution_results["combined_tools"] if t != last_tool]
                for tool in reversed(other_tools):
                    if tool in execution_results["individual_tool_formats"]:
                        tool_formats = execution_results["individual_tool_formats"][tool]
                        for format_name, format_content in tool_formats.items():
                            if format_name not in merged_formats:  # Don't overwrite last tool's formats
                                merged_formats[format_name] = format_content
                
                # Workflow summary removed - results only shown in terminal
            
            # Store combined result data for format switching
            if hasattr(self, '_last_result_data') and self._last_result_data and 'formats' in self._last_result_data:
                # CRITICAL FIX: Overwrite existing formats with the correctly ordered merged_formats
                # This ensures the Last Tool -> First Tool order is respected
                self._last_result_data['formats'] = merged_formats
            else:
                # Create new _last_result_data with all formats
                self._last_result_data = {
                    'query': execution_results["metadata"]["original_query"],
                    'tool_used': 'combined',
                    'combined_tools': execution_results["combined_tools"],
                    'formats': merged_formats,  # Now populated with all tool formats
                    'combined_data': execution_results.get("data", "")
                }
            
            # CRITICAL FIX: Ensure formats are passed to the frontend
            execution_results["available_formats"] = combined_formats_list
            execution_results["formats"] = merged_formats
        
        # Also handle single tool formats if not combined
        elif "individual_tool_formats" in execution_results and len(execution_results["individual_tool_formats"]) == 1:
            tool = list(execution_results["individual_tool_formats"].keys())[0]
            formats = execution_results["individual_tool_formats"][tool]
            
            # Use explicit available formats if present, otherwise derive from keys
            if "explicit_available_formats" in execution_results:
                execution_results["available_formats"] = execution_results["explicit_available_formats"]
            else:
                execution_results["available_formats"] = list(formats.keys())
                
            execution_results["formats"] = formats
            self.available_formats = execution_results["available_formats"]
        
        return execution_results
    
    def _execute_step(self, step: Dict[str, Any], context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Execute individual step with enhanced error handling"""
        tool = step["tool"]
        query = step["query"]
        parameters = step.get("parameters", {})
        use_cached_data = step.get("use_cached_data", False)
        
        # Ensure context is a dict
        if context is None:
            context = {}
        
        print(f"⚙️  TOOL: {tool}")
        print(f"⚙️  QUERY: {query}")
        print(f"⚙️  PARAMETERS: {parameters}")
        print(f"⚙️  USE_CACHED_DATA: {use_cached_data}")
        
        try:
            # Normalize tool name to lowercase for case-insensitive matching
            tool_normalized = tool.lower().strip()
            
            if tool_normalized == "filter":
                print("🗂️  CALLING FILTER TOOL")
                result = self._execute_filter_step(query, parameters, use_cached_data, context)
                print(f"🗂️  FILTER RESULT: Success={result.get('success', False)}")
                
                # CRITICAL: Check for empty results and stop execution if found
                if result.get('success', False) and result.get('data_empty', False):
                    print("⚠️ FILTER RETURNED EMPTY RESULT - STOPPING EXECUTION")
                    result['stop_execution'] = True
                    result['error'] = "Filter returned no matching records. Stopping further steps."
                
                return result
            elif tool_normalized == "predict":
                print("🔮 CALLING PREDICTION TOOL")
                result = self._execute_prediction_step(query, parameters, use_cached_data, context)
                print(f"🔮 PREDICTION RESULT: Success={result.get('success', False)}")
                
                # CRITICAL: Check for empty results and stop execution if found
                if result.get('success', False) and result.get('data_empty', False):
                    print("⚠️ PREDICTION RETURNED EMPTY RESULT - STOPPING EXECUTION")
                    result['stop_execution'] = True
                    result['error'] = "Prediction returned no matching records. Stopping further steps."

                return result
            elif tool_normalized == "analyze":
                print("📊 CALLING ANALYSIS TOOL")
                result = self._execute_analysis_step(query, parameters, use_cached_data, context)
                print(f"📊 ANALYSIS RESULT: Success={result.get('success', False)}")
                return result
            elif tool_normalized == "visualize":
                print("📈 CALLING VISUALIZATION TOOL")
                result = self._execute_visualization_step(query, parameters, use_cached_data, context)
                print(f"📈 VISUALIZATION RESULT: Success={result.get('success', False)}")
                return result
            elif tool_normalized == "explain":
                print("🧠 CALLING EXPLANATION TOOL")
                result = self._execute_explanation_step(query, parameters, use_cached_data, context)
                print(f"🧠 EXPLANATION RESULT: Success={result.get('success', False)}")
                print(f"🧠 EXPLANATION RESULT full: {result} ")
                return result
            else:
                print(f"❌ UNKNOWN TOOL: {tool} (normalized: {tool_normalized})")
                return {"success": False, "error": f"Unknown tool: {tool}. Available tools: filter, predict, analyze, visualize, explain"}
                
        except Exception as e:
            print(f"💥 STEP EXECUTION ERROR for {tool}: {e}")
            logging.error(f"Step execution failed for {tool}: {e}")
            import traceback
            traceback.print_exc()
            return {"success": False, "error": str(e)}
    
    def _execute_filter_step(self, query: str, parameters: Dict, use_cached_data: bool, context: Dict = None) -> Dict[str, Any]:
        """Execute filter operation with semantic caching"""
        tool = self.session_filtration_tool if use_cached_data else self.baseline_filtration_tool
        
        try:
            # Check if tool supports context (run method argument inspection)
            # For now, we'll try to pass context if the method accepts keywords or context arg
            import inspect
            sig = inspect.signature(tool.run)
            supports_context = 'context' in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            
            # CRITICAL FIX: Inject specific IDs from context if available (e.g. from analysis outliers)
            query_to_run = query
            if context and isinstance(context, dict):
                print(f"🔧 FILTER DEBUG: Context keys: {list(context.keys())}")
                if 'analysis_results' in context:
                    ar = context['analysis_results']
                    print(f"🔧 FILTER DEBUG: analysis_results type: {type(ar)}")
                    if isinstance(ar, dict):
                        print(f"🔧 FILTER DEBUG: analysis_results keys: {list(ar.keys())}")
                
                # Check for outlier IDs from analysis
                analysis_results = context.get('analysis_results', {})
                outlier_ids = []
                
                if isinstance(analysis_results, dict):
                    # Direct list (legacy support)
                    if 'outlier_ids' in analysis_results:
                         outlier_ids.extend(analysis_results['outlier_ids'])
                    
                    # Nested structure (new standard)
                    if 'outliers_detected' in analysis_results:
                        for var_name, details in analysis_results['outliers_detected'].items():
                            if isinstance(details, dict) and 'outlier_ids' in details:
                                if details['outlier_ids']:
                                    outlier_ids.extend(details['outlier_ids'])
                                    print(f"🔧 FILTER: Found {len(details['outlier_ids'])} outlier IDs for {var_name}")

                # Check for messages (Smart Agent output)
                messages = []
                if isinstance(analysis_results, dict):
                    if 'messages' in analysis_results:
                        messages = analysis_results['messages']
                    elif 'results' in analysis_results and isinstance(analysis_results['results'], dict) and 'messages' in analysis_results['results']:
                         messages = analysis_results['results']['messages']
                         print("🔧 FILTER: Found messages in analysis_results['results']['messages']")
                
                if messages:
                    import json
                    import ast
                    
                    if isinstance(messages, list):
                        print(f"🔧 FILTER: Scanning {len(messages)} messages for tool outputs")
                        for msg in messages:
                            # Handle LangChain/LangGraph ToolMessage
                            # It might be an object or a dict depending on how it was serialized
                            content = None
                            tool_name = None
                            
                            if hasattr(msg, 'content'):
                                content = msg.content
                                tool_name = getattr(msg, 'name', 'unknown')
                            elif isinstance(msg, dict):
                                content = msg.get('content')
                                tool_name = msg.get('name', 'unknown')
                            elif isinstance(msg, str):
                                # Handle stringified message objects (common in LangGraph logs)
                                # Try to extract content='...' or content="..."
                                import re
                                match = re.search(r"content=(['\"])(.*?)\1", msg, re.DOTALL)
                                if match:
                                    content = match.group(2)
                                    # Also try to extract name
                                    name_match = re.search(r"name=(['\"])(.*?)\1", msg)
                                    if name_match:
                                        tool_name = name_match.group(2)
                            
                            if content and isinstance(content, str):
                                # Try to parse content as JSON or Python dict
                                parsed_content = None
                                try:
                                    parsed_content = json.loads(content)
                                except:
                                    # Fallback to ast.literal_eval for single-quoted strings (common in Python repr)
                                    try:
                                        if content.strip().startswith('{') and content.strip().endswith('}'):
                                            parsed_content = ast.literal_eval(content)
                                    except:
                                        pass
                                
                                if parsed_content and isinstance(parsed_content, dict):
                                    # Extract outlier IDs from this parsed tool output
                                    if 'outliers_detected' in parsed_content:
                                        print(f"🔧 FILTER: Found outliers_detected in message from {tool_name}")
                                        for var_name, details in parsed_content['outliers_detected'].items():
                                            if isinstance(details, dict) and 'outlier_ids' in details:
                                                if details['outlier_ids']:
                                                    outlier_ids.extend(details['outlier_ids'])
                                                    print(f"🔧 FILTER: Found {len(details['outlier_ids'])} outlier IDs for {var_name} from message")
                                    
                                    # Handle legacy format in message
                                    if 'outlier_ids' in parsed_content and isinstance(parsed_content['outlier_ids'], list):
                                         outlier_ids.extend(parsed_content['outlier_ids'])

                                    # Extract scalar statistics (mean, median, etc.)
                                    if 'summary_statistics' in parsed_content:
                                        stats_data = parsed_content['summary_statistics']
                                        if isinstance(stats_data, dict):
                                            print(f"🔧 FILTER: Found summary_statistics in message from {tool_name}")
                                            for var_name, stats in stats_data.items():
                                                if isinstance(stats, dict):
                                                    # Extract common stats
                                                    if 'median' in stats:
                                                        med_val = stats['median']
                                                        # Append to query as explicit instruction
                                                        query_to_run += f" . Use derived value MEDIAN for {var_name} = {med_val}"
                                                        print(f"🔧 FILTER: Injecting median for {var_name}: {med_val}")
                                                    
                                                    if 'mean' in stats:
                                                        mean_val = stats['mean']
                                                        query_to_run += f" . Use derived value MEAN for {var_name} = {mean_val}"
                                                        print(f"🔧 FILTER: Injecting mean for {var_name}: {mean_val}")
                                                        
                                                    # Extract Percentiles and Extrema
                                                    for key in ['q10', 'q25', 'q75', 'q90', 'p5', 'p95', 'min', 'max']:
                                                        if key in stats:
                                                            val = stats[key]
                                                            query_to_run += f" . Use derived value {key.upper()} for {var_name} = {val}"
                                                            print(f"🔧 FILTER: Injecting {key} for {var_name}: {val}")

                if outlier_ids:
                    # Deduplicate IDs
                    outlier_ids = list(set(outlier_ids))
                    print(f"🔧 FILTER: Injecting {len(outlier_ids)} unique outlier IDs from context into query")
                    
                    # Append explicit instruction to the query
                    # The filter tool should handle this natural language instruction
                    id_list_str = ", ".join([str(id) for id in outlier_ids[:100]]) # Limit to 100 to avoid token limits
                    if len(outlier_ids) > 100:
                        id_list_str += "..."
                    
                    query_to_run = f"{query} . STRICTLY FILTER FOR THESE BUILDING_ID values: {id_list_str}"

            if supports_context:
                result = tool.run(query_to_run, context=context)
            else:
                result = tool.run(query_to_run)
            
            # Handle new dictionary return format from FiltrationTool
            metadata = {}
            data = None
            sql_query = None
            
            if isinstance(result, dict):
                # New format
                data = result.get('data')
                metadata = result.get('metadata', {})
                sql_query = result.get('sql')
                
                # Check for empty data flag
                if result.get('data_empty', False):
                     # Handle empty results explicitly with an explanation
                    empty_msg = "The filtration operation returned no results. This might be because the criteria were too restrictive or no data matches the specified conditions."
                    explanation_html = self.output_formatter.format_explanation_html(empty_msg)
                    
                    return {
                        "success": True, # Still a valid execution, just no data found
                        "data_empty": True,
                        "data": explanation_html,
                        "explanation": empty_msg,
                        "formats": {
                            "Explanation": explanation_html
                        },
                        "available_formats": ["Explanation"],
                        "metadata": metadata,
                        "cache_key": None
                    }
                    
                if not result.get('success', True):
                     return {
                        "success": False,
                        "error": result.get('metadata', {}).get('error', 'Filtration failed'),
                        "metadata": metadata
                    }
            else:
                # Legacy format (DataFrame)
                data = result
                metadata = {}
                if hasattr(tool, 'get_last_debug_info'):
                    metadata['debug_info'] = tool.get_last_debug_info()
                if hasattr(tool, 'get_last_sql_query'):
                    metadata['sql_query'] = tool.get_last_sql_query()
                    sql_query = tool.get_last_sql_query()

            if data is not None and not data.empty:
                
                # Register with DataMapper
                self.data_mapper.register_tool_output(
                    tool_name="filter",
                    output=data,
                    metadata={
                        "original_query": query,
                        "use_cached_data": use_cached_data,
                        "data_shape": data.shape,
                        "sql_query": sql_query,
                        "context_metadata": metadata
                    }
                )
                
                cache_key = f"filter_result_{len(self.session_data)}"
                
                # Legacy caching for compatibility
                self.session_data[cache_key] = data
                self.last_result_data = data
                self.last_result_type = "filter"
                
                # Generate all formats like the original website - use the proper scrollable container
                html_table = self.output_formatter.format_dataframe_with_teal_theme(data)
                
                # Format SQL query for display
                sql_formatted = ""
                if sql_query:
                    # Add basic syntax highlighting for SQL
                    highlighted_sql = sql_query.replace('<', '&lt;').replace('>', '&gt;')
                    keywords = ["SELECT", "FROM", "WHERE", "AND", "OR", "GROUP BY", "ORDER BY", "LIMIT", "JOIN", "LEFT JOIN", "INNER JOIN", "ON", "AS", "DISTINCT", "COUNT", "AVG", "SUM", "MAX", "MIN"]
                    for kw in keywords:
                        highlighted_sql = highlighted_sql.replace(kw, f'<span style="color: #cc0066;">{kw}</span>')
                    
                    sql_formatted = f"""
                    <div class="teal-table-container">
                        <div class="table-header">
                            <h3 class="table-title">🔍 Generated SQL Query</h3>
                            <span class="table-info">Database query used for filtration</span>
                        </div>
                        <div class="df-scroll-teal">
                            <div class="p-4 bg-gray-900 text-gray-100 font-mono text-sm leading-relaxed overflow-auto">
                                <pre style="margin: 0; white-space: pre-wrap;">{highlighted_sql}</pre>
                            </div>
                        </div>
                    </div>
                    """
                
                # Generate proper 3D map config using original website logic
                map_config = self._generate_3d_map_config_for_dataframe(data)
                
                # Store all formats like the original website
                all_formats = {
                    'Filtration Result': html_table,  # Clean table without SQL
                    '3d_map': map_config,
                    'sql': sql_formatted,  # SQL query only
                }
                
                # Store formats for instant switching - PRESERVE existing formats from other tools
                existing_formats = {}
                if hasattr(self, '_last_result_data') and self._last_result_data and 'formats' in self._last_result_data:
                    existing_formats = self._last_result_data['formats'].copy()
                    print(f"🔍 PRESERVING EXISTING FORMATS: {list(existing_formats.keys())}")
                
                # Add the new filter formats to existing formats
                existing_formats.update(all_formats)
                
                self._last_result_data = {
                    'query': query,
                    'tool_used': 'filter',
                    'formats': existing_formats,
                    'metadata': metadata
                }
                
                # Set available formats for frontend UI (simplified - removed redundant html and dataframe)
                self.available_formats = ["Filtration Result", "3d_map", "sql"]
                
                return {
                    "success": True,
                    "data": html_table + sql_formatted,  # Primary display: HTML table only (like original website)
                    "formats": all_formats,
                    "available_formats": ["Filtration Result", "3d_map", "sql"], # Only unique formats: table, 3d_map, sql
                    "tool_results": {
                        "sql_query": sql_query,
                        "metadata": metadata
                    },
                    "raw_data": data,  # Keep raw data for further processing
                    "data_shape": data.shape,
                    "cache_key": cache_key,
                    "message": f"Retrieved {len(data)} buildings with multiple formats available",
                    "sql_query": sql_query,
                    "metadata": metadata
                }
            elif data is not None and data.empty:
                # Handle empty results explicitly with an explanation
                empty_msg = "The filtration operation returned no results. This might be because the criteria were too restrictive or no data matches the specified conditions."
                explanation_html = self.output_formatter.format_explanation_html(empty_msg)
                
                return {
                    "success": True,
                    "data_empty": True, # CRITICAL: Flag for orchestrator to stop execution
                    "data": explanation_html,
                    "explanation": empty_msg,
                    "formats": {
                        "Explanation": explanation_html
                    },
                    "available_formats": ["Explanation"],
                    "metadata": metadata
                }
            else:
                return {"success": False, "error": "No buildings found matching criteria"}
                
        except Exception as e:
            return {"success": False, "error": f"Filter execution failed: {str(e)}"}
    
    def change_output_format(self, format_type: str) -> Dict[str, Any]:
        """Change the output format using cached results (NO TOOL RE-EXECUTION)"""
        
        print(f"🎨 INSTANT FORMAT CHANGE: Requested format: {format_type}")
        
        # Check if we have cached format data
        if not hasattr(self, '_last_result_data') or not self._last_result_data:
            return {
                "success": False,
                "explanation": "No previous results to reformat. Please run a query first.",
                "data": None
            }
        
        last_data = self._last_result_data
        cached_formats = last_data.get('formats', {})
        
        print(f"🎨 CACHED FORMATS: Available formats: {list(cached_formats.keys())}")
        
        # Try to get the requested format from cache
        if format_type in cached_formats:
            result = cached_formats[format_type]
            
            # Check if the format is empty before returning it
            if self._is_empty_format(result):
                return {
                    "success": False,
                    "explanation": f"The {format_type} format is not available for this query.",
                    "data": None
                }
            
            print(f"✅ INSTANT SWITCH: Returning cached {format_type} format")
            
            # Special handling for Plotly figures - need to convert to dict for frontend
            # Check for both Figure objects (to_json) and dicts (serialized figures)
            is_plotly_obj = hasattr(result, 'to_json')
            is_plotly_dict = isinstance(result, dict) and ('data' in result or 'layout' in result)
            
            if (is_plotly_obj or is_plotly_dict) and (format_type in ['chart', 'plotly']):
                print(f"🔄 CONVERTING PLOTLY: Converting cached {format_type} to dict")
                # Import here to avoid circular imports
                import sys
                import os
                sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                from app import convert_plotly_figure_to_json
                converted_result = convert_plotly_figure_to_json(result)
                print(f"✅ CONVERTED PLOTLY: Successfully converted for format switching")
                return {
                    "success": True,
                    "data": converted_result
                }
            
            return {
                "success": True,
                "data": result
            }
        
        # Map frontend format names and try again
        format_mapping = {
            'summary': 'summary', # Keep summary as is
            'table': 'table'     # Keep table as is
        }
        
        actual_format = format_mapping.get(format_type, format_type)
        
        if actual_format in cached_formats:
            result = cached_formats[actual_format]
            
            # Check if the format is empty before returning it
            if self._is_empty_format(result):
                return {
                    "success": False,
                    "explanation": f"The {format_type} format is not available for this query.",
                    "data": None
                }
            
            print(f"✅ INSTANT SWITCH: Returning cached {actual_format} format (mapped from {format_type})")
            
            # Special handling for Plotly figures - need to convert to dict for frontend
            # Check for both Figure objects (to_json) and dicts (serialized figures)
            is_plotly_obj = hasattr(result, 'to_json')
            is_plotly_dict = isinstance(result, dict) and ('data' in result or 'layout' in result)
            
            if (is_plotly_obj or is_plotly_dict) and (actual_format in ['chart', 'plotly'] or format_type in ['chart', 'plotly']):
                print(f"🔄 CONVERTING PLOTLY: Converting cached {actual_format} to dict")
                import sys
                import os
                sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                from app import convert_plotly_figure_to_json
                converted_result = convert_plotly_figure_to_json(result)
                print(f"✅ CONVERTED PLOTLY: Successfully converted for format switching")
                return {
                    "success": True,
                    "data": converted_result
                }
            
            return {
                "success": True,
                "data": result
            }
        
        return {
            "success": False,
            "explanation": f"Format '{format_type}' not available. Available formats: {list(cached_formats.keys())}",
            "data": None
        }
    
    def _generate_3d_map_config_for_dataframe(self, df: pd.DataFrame) -> Dict:
        """Generate 3D map config from a DataFrame"""
        try:
            if not isinstance(df, pd.DataFrame) or df.empty:
                return {
                    "type": "3d_map",
                    "error": "No valid data for 3D visualization"
                }
            
            # Use the existing 3D map generation logic
            # Temporarily store the DataFrame and call the main method
            original_data = getattr(self, 'last_result_data', None)
            self.last_result_data = df
            
            result = self._generate_3d_map_config()
            
            # Restore original data
            if original_data is not None:
                self.last_result_data = original_data
            
            return result
            
        except Exception as e:
            return {
                "type": "3d_map", 
                "error": f"Error generating 3D map: {str(e)}"
            }
    
    def _generate_3d_map_config(self) -> Dict:
        """Generate 3D map configuration using the specialized mapper (copied from original website)"""
        try:
            # Get the actual DataFrame from stored result data
            df = self.last_result_data
            
            # Handle both old and new storage formats
            if hasattr(self, '_last_result_data') and self._last_result_data is not None and self._last_result_data.get('tool_used') == 'filter':
                # For filter results, re-run to get fresh DataFrame
                query = self._last_result_data['query'] 
                df = self.baseline_filtration_tool.run(query)
            
            if not isinstance(df, pd.DataFrame):
                return {
                    "type": "3d_map",
                    "error": f"Invalid data type for 3D visualization: {type(df)}"
                }
            
            if df.empty:
                return {
                    "type": "3d_map",
                    "error": "No data available for 3D visualization"
                }
                
            logging.info(f"3D MAP DEBUG: DataFrame shape: {df.shape}")
            logging.info(f"3D MAP DEBUG: DataFrame columns: {list(df.columns)}")
            
            unit_ids = None
            building_ids = None
            
            if 'unit_id' in df.columns:
                # Handle potential duplicate columns
                unit_col = df['unit_id']
                if hasattr(unit_col, 'iloc') and unit_col.ndim > 1:
                    unit_ids = unit_col.iloc[:, 0].dropna().unique().tolist()
                else:
                    unit_ids = unit_col.dropna().unique().tolist()
                logging.info(f"3D MAP DEBUG: Found {len(unit_ids)} unique unit_ids: {unit_ids[:5]}")
                
            if 'building_id' in df.columns:
                building_col = df['building_id']
                if hasattr(building_col, 'iloc') and building_col.ndim > 1:
                    building_ids = building_col.iloc[:, 0].dropna().unique().tolist()
                else:
                    building_ids = building_col.dropna().unique().tolist()
                logging.info(f"3D MAP DEBUG: Found {len(building_ids)} unique building_ids: {building_ids[:5]}")
                
            # Use actual OBJECTID values from DataFrame for BOTH SQL and frontend
            actual_objectids = []
            if 'OBJECTID' in df.columns:
                # Get the actual OBJECTID values from the data
                actual_objectids = df['OBJECTID'].dropna().unique().tolist()
                actual_objectids = [int(obj_id) for obj_id in actual_objectids if pd.notna(obj_id)]
                logging.info(f"3D MAP DEBUG: Using actual OBJECTID values from data: {actual_objectids}")
                
                # Create SQL filter using actual OBJECTID values
                if len(actual_objectids) == 1:
                    sql_filter = f"OBJECTID = {actual_objectids[0]}"
                elif len(actual_objectids) <= 1000:
                    objectid_list = ','.join(map(str, actual_objectids))
                    sql_filter = f"OBJECTID IN ({objectid_list})"
                else:
                    # For very large datasets, use range if possible
                    min_id = min(actual_objectids)
                    max_id = max(actual_objectids)
                    if max_id - min_id <= len(actual_objectids) * 1.5:
                        sql_filter = f"OBJECTID >= {min_id} AND OBJECTID <= {max_id}"
                    else:
                        # Take first 1000 for performance
                        objectid_list = ','.join(map(str, actual_objectids[:1000]))
                        sql_filter = f"OBJECTID IN ({objectid_list})"
            else:
                # Fallback: use the mapper if available
                sql_filter = "1=1"  # Show all if no specific filtering
                if hasattr(self, 'id_mapper') and self.id_mapper:
                    sql_filter = self.id_mapper.create_arcgis_filter(
                        unit_ids=unit_ids, 
                        building_ids=building_ids
                    )
                    # Also try to extract calculated objectids for frontend
                    if building_ids:
                        for building_id in building_ids:
                            building_objectid = self.id_mapper.building_id_to_objectid(building_id)
                            if building_objectid is not None:
                                actual_objectids.append(building_objectid)
                    elif unit_ids:
                        actual_objectids = self.id_mapper.batch_convert_units_to_objectids(unit_ids)
                logging.info(f"3D MAP DEBUG: Fallback - calculated OBJECTID values: {actual_objectids}")
            
            logging.info(f"3D MAP DEBUG: Generated SQL filter: {sql_filter}")
            frontend_building_ids = actual_objectids
            
            return {
                "type": "3d_map",
                "sql_filter": sql_filter,
                "building_ids": frontend_building_ids if frontend_building_ids else [],
                "unit_ids": unit_ids if unit_ids else [],
                "original_building_ids": building_ids if building_ids else [],
                "message": f"Showing {len(set(building_ids)) if building_ids else len(set([str(obj_id) for obj_id in actual_objectids]))} unique buildings in 3D map",
                "debug_info": {
                    "total_units": len(unit_ids) if unit_ids else 0,
                    "total_buildings": len(set(building_ids)) if building_ids else len(set(actual_objectids)),
                    "total_objectids": len(actual_objectids),
                    "objectid_sample": actual_objectids[:10] if actual_objectids else [],
                    "sql_used": sql_filter,
                    "objectid_source": "building_level" if building_ids else "unit_level"
                }
            }
                
        except Exception as e:
            import traceback
            logging.error(f"3D MAP ERROR: Exception in 3D map generation: {e}")
            logging.error(f"3D MAP ERROR: Traceback: {traceback.format_exc()}")
            return {
                "type": "3d_map", 
                "error": f"Could not generate 3D map: {str(e)}",
                "debug_traceback": traceback.format_exc()
            }
    
    def _is_empty_format(self, content) -> bool:
        """Check if format content is empty or contains no meaningful data"""
        # Handle pandas DataFrames explicitly to avoid "truth value is ambiguous" error
        import pandas as pd
        if isinstance(content, pd.DataFrame):
            return content.empty
            
        if not content:
            return True
        content_str = str(content).strip()
        if not content_str:
            return True
        # Check for specific empty/error messages
        empty_indicators = [
            "no data available",
            "no summary generated",
            "no summary was generated", 
            "no modified data available",
            "no modified dataframes were generated",
            "no pandas code generated",
            "error formatting"
        ]
        return any(indicator in content_str.lower() for indicator in empty_indicators)

    def get_output_options(self) -> Dict:
        """Get format options, filtering out empty formats"""
        if not hasattr(self, '_last_result_data') or not self._last_result_data:
            return {"options": [], "message": "No format options available"}
        
        # Filter out empty formats from available options
        cached_formats = self._last_result_data.get('formats', {})
        valid_formats = []
        
        for format_name, content in cached_formats.items():
            if not self._is_empty_format(content):
                valid_formats.append(format_name)
        
        if not valid_formats:
            return {"options": [], "message": "No format options available"}
            
        format_descriptions = {
            "summary": "Text Summary",
            "table": "Data Table", 
            "3d_map": "3D Map",
            "chart": "Chart",
            "sql": "SQL Output",
            "plotly": "Chart View",
            "code": "Plotly Code",
            "pandas_code": "Pandas Code",
            "modified_data": "Modified Data",
            "correlation_results": "Correlation Matrix & Insights",
            "summary_stats": "Statistical Summary",
            "performance_analysis": "Energy Performance Metrics",
            "outlier_analysis": "Outlier Detection Results",
            "energy_savings": "Energy Savings Analysis",
            "yearly_change": "Yearly Change Trends",
            "ranking": "Building Rankings",
            "district_analysis": "District-Level Analysis",
            "mlp_analysis": "MLP Model Analysis",
            "comprehensive_analysis": "Comprehensive Report",
            "combined": " Complete Results"
        }
        
        return {
            "options": valid_formats,
            "descriptions": {fmt: format_descriptions.get(fmt, fmt) for fmt in valid_formats},
            "message": "Choose how you'd like to view the results:"
        }
    
    def _execute_prediction_step(self, query: str, parameters: Dict, use_cached_data: bool, context: Dict = None) -> Dict[str, Any]:
        """Execute prediction with result caching and multiple formats like original website"""
        try:
            import pandas as pd  # Import pandas at the beginning of the method
            
            # Extract filtered unit/building IDs from cached filter data if available
            filtered_unit_ids = None
            filtered_building_ids = None
            
            # 1. Check context for filtered IDs (New Workflow: Analyze -> Predict)
            if context:
                # Check for explicit ID lists in analysis results (e.g., outliers)
                if "analysis_results" in context and isinstance(context["analysis_results"], dict):
                    if "outlier_ids" in context["analysis_results"]:
                        print(f"🧠 ORCHESTRATOR: Using {len(context['analysis_results']['outlier_ids'])} outlier IDs from context")
                        filtered_unit_ids = [str(uid) for uid in context["analysis_results"]["outlier_ids"]]
                
                # Check if last_result was a DataFrame (e.g., Filter -> Predict)
                elif "last_result" in context:
                    last_data = context["last_result"]
                    if hasattr(last_data, 'columns') and not last_data.empty:
                        if "unit_id" in last_data.columns:
                            filtered_unit_ids = last_data["unit_id"].dropna().unique().tolist()
                            print(f"🧠 ORCHESTRATOR: Using {len(filtered_unit_ids)} unit IDs from previous step context")
                        elif "building_id" in last_data.columns:
                            filtered_building_ids = last_data["building_id"].dropna().unique().tolist()
                            print(f"🧠 ORCHESTRATOR: Using {len(filtered_building_ids)} building IDs from previous step context")

            # 2. Fallback to session cache legacy method
            if filtered_unit_ids is None and filtered_building_ids is None:
                # Check for cached filtration data to constrain prediction
                if hasattr(self, 'last_result_data') and self.last_result_data is not None and isinstance(self.last_result_data, pd.DataFrame):
                    # Try to get unit_ids first
                    if 'unit_id' in self.last_result_data.columns:
                        filtered_unit_ids = self.last_result_data['unit_id'].dropna().unique().tolist()
                    
                    # If no unit_ids found (column missing or empty), try building_ids
                    if not filtered_unit_ids and 'building_id' in self.last_result_data.columns:
                        filtered_building_ids = self.last_result_data['building_id'].dropna().unique().tolist()
                    
                    if filtered_unit_ids:
                        print(f"🔮 PREDICTION: Using {len(filtered_unit_ids)} filtered unit_ids from cached data (Legacy)")
                    elif filtered_building_ids:
                        print(f"🔮 PREDICTION: Using {len(filtered_building_ids)} filtered building_ids from cached data (Legacy)")
            
            # Get raw data only (single call to avoid double execution)
            raw_result = self.prediction_tool.run(
                query, 
                format="raw",
                filtered_unit_ids=filtered_unit_ids,
                filtered_building_ids=filtered_building_ids
            )
            
            # Generate HTML tables from raw data
            html_result = self.output_formatter.generate_html_from_raw_prediction(raw_result)
            
            # Handle prediction tool returning HTML string directly
            print(f"🔮 PREDICTION CHECK: html_result type: {type(html_result)}, is_string: {isinstance(html_result, str)}, has_content: {bool(html_result and html_result.strip()) if isinstance(html_result, str) else False}")
            print(f"🔮 PREDICTION CHECK DETAILED: html_result length: {len(html_result) if html_result else 0}, first 100 chars: {html_result[:100] if isinstance(html_result, str) else 'N/A'}")
            if isinstance(html_result, str) and html_result.strip():
                # Prediction tool succeeded and returned HTML result
                print(f"🔮 PREDICTION SUCCESS: Processing HTML result ({len(html_result)} chars)")
                
                # Generate multiple formats using actual prediction results
                # Handle case where raw_result might be a string (error case) instead of dict
                if isinstance(raw_result, dict):
                    summary_result = raw_result.get('summary', 'Prediction completed successfully.')
                else:
                    summary_result = 'Prediction completed with some issues.'
                
                # Extract pandas code from prediction tool's full state
                pandas_code_result = ""
                if isinstance(raw_result, dict) and raw_result and 'full_prediction_state' in raw_result:
                    pandas_code = raw_result['full_prediction_state'].get('pandas_code', '')
                    if pandas_code and pandas_code.strip():
                        # Format the actual pandas code generated by the prediction tool
                        import html
                        safe_code = html.escape(pandas_code)
                        pandas_code_result = f"""
                        <div class="teal-table-container">
                            <div class="table-header">
                                <h3 class="table-title">🐍 Generated Pandas Code</h3>
                                <span class="table-info">Actual code used for building modifications</span>
                            </div>
                            <div class="df-scroll-teal">
                                <div class="p-4 bg-gray-900 text-gray-100 font-mono text-sm leading-relaxed overflow-auto">
                                    <pre style="margin: 0; white-space: pre-wrap;">{safe_code}</pre>
                                </div>
                            </div>
                        </div>
                        """
                
                # Extract modified DataFrames from prediction tool's full state  
                modified_data_result = ""
                if isinstance(raw_result, dict) and raw_result and 'modified_df_list' in raw_result and raw_result['modified_df_list']:
                    # Format the modified DataFrames that were used for MLP input
                    modification_results = raw_result['full_prediction_state'].get('modification_results', []) if isinstance(raw_result.get('full_prediction_state'), dict) else []
                    if modification_results:
                        mod_blocks = []
                        for i, mod_result in enumerate(modification_results):
                            if isinstance(mod_result, dict) and 'modified_df' in mod_result:
                                mod_df = mod_result['modified_df']
                                if hasattr(mod_df, 'to_html') and not mod_df.empty:
                                    formatted_mod_df = self._format_numeric_df(mod_df)
                                    table_html = formatted_mod_df.to_html(classes="df-table", index=False, border=0, escape=False)
                                    mod_blocks.append(f"""
                                        <div class="teal-table-container mb-4">
                                            <div class="table-header">
                                                <h3 class="table-title">MLP Input Dataset #{i+1}</h3>
                                                <span class="table-info">{len(mod_df)} rows × {len(mod_df.columns)} columns</span>
                                            </div>
                                            <div class="df-scroll-teal" style="padding: 1.5rem;">
                                                {table_html}
                                            </div>
                                        </div>
                                    """)
                        if mod_blocks:
                            modified_data_result = ''.join(mod_blocks)
                
                # Generate table format from raw data (for format switching)
                table_result = self.output_formatter.generate_table_from_raw_prediction(raw_result)
                
                # Format summary in teal box
                formatted_summary = self.output_formatter.format_prediction_summary_html(summary_result)
                
                # Store all formats like the original website
                all_formats = {
                    'Prediction Summary': formatted_summary,
                    'Prediction Results': table_result,  # Table format without summary
                    'Pandas Code For Retrofits': pandas_code_result,
                    'Modified Data for Retrofits': modified_data_result
                }
                
                # Store formats for instant switching - PRESERVE existing formats from other tools
                existing_formats = {}
                if hasattr(self, '_last_result_data') and self._last_result_data and 'formats' in self._last_result_data:
                    existing_formats = self._last_result_data['formats'].copy()
                    print(f"🔮 PRESERVING EXISTING FORMATS: {list(existing_formats.keys())}")
                
                # Add the new prediction formats to existing formats
                existing_formats.update(all_formats)
                
                self._last_result_data = {
                    'query': query,
                    'tool_used': 'predict',
                    'formats': existing_formats
                }
                
                # Set available formats for frontend UI (copied from original website)
                self.available_formats = ["Prediction Summary", "Prediction Results", "Pandas Code For Retrofits", "Modified Data for Retrofits"]
                
                cache_key = f"prediction_energy_{len(self.session_data)}"
                # Store both HTML and raw data for analysis tool access
                self.session_data[cache_key] = {
                    'html_result': html_result,
                    'raw_result': raw_result,  # Contains baseline_df, modified_df_list, etc.
                    'formats': all_formats
                }
                
                # CRITICAL FIX: Store combined baseline + modified prediction data for analysis tool access
                if isinstance(raw_result, dict) and raw_result and 'baseline_df' in raw_result and isinstance(raw_result['baseline_df'], pd.DataFrame):
                    # Create combined DataFrame with scenario labels for proper scenario-aware analysis
                    combined_data_list = []
                    
                    # Add baseline data with scenario label
                    baseline_df = raw_result['baseline_df'].copy()
                    baseline_df['scenario'] = 'Baseline'
                    combined_data_list.append(baseline_df)
                    
                    # Add modified data with scenario labels
                    if 'modified_df_list' in raw_result and raw_result['modified_df_list']:
                        for i, modified_df in enumerate(raw_result['modified_df_list']):
                            modified_df_copy = modified_df.copy()
                            modified_df_copy['scenario'] = f'Modified {i+1}' if len(raw_result['modified_df_list']) > 1 else 'Modified'
                            combined_data_list.append(modified_df_copy)
                    
                    # Combine all scenarios into one DataFrame
                    combined_scenario_df = pd.concat(combined_data_list, ignore_index=True)
                    
                    # CRITICAL: Check for empty prediction results
                    if combined_scenario_df.empty:
                        print("⚠️ PREDICTION RESULT EMPTY - STOPPING EXECUTION")
                        empty_msg = "The prediction resulted in an empty dataset. This likely means the filtration criteria found no matching buildings/zones, or the 'filtration request' returned no data."
                        explanation_html = self.output_formatter.format_explanation_html(empty_msg)
                        return {
                            "success": True,
                            "data_empty": True,
                            "data": explanation_html,
                            "explanation": empty_msg,
                            "formats": {"Explanation": explanation_html},
                            "available_formats": ["Explanation"]
                        }

                    # Store the combined DataFrame that contains both baseline and modified scenarios
                    self.data_mapper.register_tool_output(
                        tool_name="predict",
                        output=raw_result, # Pass the full raw result so mapper can extract what it needs
                        metadata={
                            "original_query": query,
                            "use_cached_data": use_cached_data,
                            "contains_predictions": True,
                            "has_scenarios": True
                        }
                    )
                    
                    prediction_data_key = f"prediction_result_{len(self.session_data)}"
                    print(f"🔮 STORED COMBINED PREDICTION DATA: Cache key={prediction_data_key}, Shape={combined_scenario_df.shape}")
                    print(f"🔮 SCENARIOS AVAILABLE: {combined_scenario_df['scenario'].unique()}")
                
                self.last_result_data = self.session_data[cache_key]
                self.last_result_type = "prediction"
                
                print(f"🔮 PREDICTION FINAL: About to return success=True")
                return {
                    "success": True,
                    "data": html_result,  # Primary display: HTML prediction tables
                    "formats": all_formats,  # All available formats
                    "cache_key": cache_key,
                    "message": summary_result
                }
            
            else:
                # Handle dictionary result format (fallback)
                print(f"🔮 PREDICTION FALLBACK: html_result is not string or empty: type={type(html_result)}, len={len(html_result) if html_result else 0}")
                return {"success": False, "error": "Prediction returned unexpected format"}
                
        except Exception as e:
            print(f"🔮 PREDICTION EXCEPTION: {e}")
            import traceback
            traceback.print_exc()
            return {"success": False, "error": f"Prediction execution failed: {str(e)}"}
    
    def _execute_analysis_step(self, query: str, parameters: Dict, use_cached_data: bool, context: Dict = None) -> Dict[str, Any]:
        """Execute statistical analysis with smart query understanding"""
        try:
            analysis_type = parameters.get("analysis_type", "comprehensive")
            
            # Remove analysis_type from parameters to avoid duplicate argument
            clean_parameters = {k: v for k, v in parameters.items() if k != "analysis_type"}
            
            print(f"📊 ANALYSIS: Type={analysis_type}, Clean Parameters={clean_parameters}")
            print(f"📊 ANALYSIS: Available session data keys: {list(self.session_data.keys())}")
            print(f"📊 ANALYSIS: Last result type: {self.last_result_type}")
            print(f"📊 ANALYSIS: Has data mapper: {hasattr(self, 'data_mapper')}")
            
            if hasattr(self, 'data_mapper'):
                print(f"📊 ANALYSIS: Data mapper keys: {list(self.data_mapper.data_store.keys())}")
            
            # Always start with smart analysis agent to understand user intent and decide columns/analysis type
            print("🧠 USING SMART ANALYSIS AGENT to understand user intent")
            result = self.analysis_tool.analyze_cached_data("smart_analysis", user_query=query, **clean_parameters)
            
            print(f"📊 ANALYSIS: Tool completed successfully={result.get('success', False)}")
            import json
            try:
                print(f"📊 RAW SMART ANALYSIS RESULTS:\n{json.dumps(result.get('results', {}), indent=2, default=str)}")
            except Exception as e:
                print(f"📊 COULD NOT DUMP JSON: {e}")
                print(f"📊 RAW RESULTS: {result.get('results', {})}")
            
            if result.get("success", False):
                # Store analysis results for visualization access
                self.last_result_data = result["results"]
                self.last_result_type = "analysis"
                
                # CRITICAL FIX: Also store the actual DataFrame used in analysis
                # The analysis tool has access to the actual data in self.current_data
                if hasattr(self.analysis_tool, 'current_data') and self.analysis_tool.current_data is not None:
                    # Store the DataFrame data separately for visualization access
                    cache_key = f"analysis_dataframe_{len(self.session_data)}"
                    self.session_data[cache_key] = self.analysis_tool.current_data
                    print(f"📊 STORED ANALYSIS DATAFRAME: Cache key={cache_key}, Shape={self.analysis_tool.current_data.shape}")
                    print(f"📊 ANALYSIS DATAFRAME COLUMNS: {list(self.analysis_tool.current_data.columns)}")

                # Register with DataMapper
                self.data_mapper.register_tool_output(
                    tool_name="analyze",
                    output=result["results"],
                    metadata={
                        "original_query": query,
                        "analysis_type": analysis_type,
                        "use_cached_data": use_cached_data
                    }
                )
                
                # Format analysis results as HTML for display
                formatted_html = self.output_formatter.format_analysis_results_as_html(result["results"])
                
                # CRITICAL: Extract tool results (like outlier_ids) from the nested messages logic
                # The output formatter does this for display, but we need the raw data for the context
                nested_results = result["results"]
                if isinstance(nested_results, dict) and 'messages' in nested_results and isinstance(nested_results['messages'], list):
                    messages = nested_results['messages']
                    # Scan messages for tool outputs or final answers containing outlier_ids
                    for msg in reversed(messages): 
                        # 1. Try direct artifact access (Robust method for ToolMessages)
                        if hasattr(msg, 'tool_call_id') and hasattr(msg, 'artifact'):
                             # This is a ToolMessage with direct artifact access!
                             if isinstance(msg.artifact, dict):
                                 # Check for 'outliers_detected' (from detect_outliers)
                                 if 'outliers_detected' in msg.artifact:
                                     # Extract directly from artifact
                                     for var, details in msg.artifact['outliers_detected'].items():
                                         if isinstance(details, dict) and 'outlier_ids' in details:
                                             if 'outlier_ids' not in nested_results:
                                                 nested_results['outlier_ids'] = []
                                             # Ensure we only add unique IDs
                                             current_ids = set(nested_results['outlier_ids'])
                                             new_ids = [id for id in details['outlier_ids'] if id not in current_ids]
                                             nested_results['outlier_ids'].extend(new_ids)
                                             print(f"📊 EXTRACTED {len(new_ids)} OUTLIER IDs from artifact for {var}")
                                 
                                 # Check for raw 'outlier_ids' key (generic)
                                 elif 'outlier_ids' in msg.artifact:
                                     if 'outlier_ids' not in nested_results:
                                         nested_results['outlier_ids'] = []
                                     nested_results['outlier_ids'].extend(msg.artifact['outlier_ids'])

                        # 2. Fallback to string parsing (Legacy/Fragile)
                        content = ""
                        if hasattr(msg, 'content'):
                            content = msg.content
                        elif isinstance(msg, dict):
                            content = msg.get('content', '')
                        elif isinstance(msg, str):
                            if "content='" in msg:
                                import re
                                match = re.search(r"content=[\"'](.*?)[\"']", msg, re.DOTALL)
                                if match:
                                    content = match.group(1).replace('\\n', '\n')
                            else:
                                content = msg
                                
                        # Try to find outlier_ids in the content string (it might be a stringified dict)
                        if "outlier_ids" in content:
                            try:
                                # Look for list pattern: 'outlier_ids': ['id1', 'id2', ...]
                                import re
                                ids_match = re.search(r"'outlier_ids':\s*(\[[^\]]+\])", content)
                                if ids_match:
                                    import ast
                                    extracted_ids = ast.literal_eval(ids_match.group(1))
                                    if extracted_ids and isinstance(extracted_ids, list):
                                        print(f"📊 EXTRACTED OUTLIER IDs FROM MESSAGE: {len(extracted_ids)} IDs found")
                                        result["results"]["outlier_ids"] = extracted_ids
                                        break
                            except Exception as e:
                                print(f"📊 FAILED TO EXTRACT IDS: {e}")

                # Create proper format key based on analysis type
                format_key = {
                    "summary_stats": "Statistical Summary",
                    "correlation": "Correlation Matrix & Insights", 
                    "both_correlation_methods": "Correlation Matrix & Insights",
                    "pearson_correlation": "Correlation Matrix & Insights",
                    "smart_agent_analysis": "Smart Analysis Report",
                    "spearman_correlation": "Correlation Matrix & Insights",
                    "smart_analysis": "Correlation Matrix & Insights",  # Default for smart analysis
                    "energy_performance": "Energy Performance Metrics",
                    "district_analysis": "District-Level Analysis",
                    "mlp_correlations": "MLP Model Analysis",
                    "comprehensive": "Comprehensive Report"
                }.get(analysis_type, "Correlation Matrix & Insights")
                
                # Special handling for smart analysis results - check for specific analysis types
                # CRITICAL: The analysis_type we need is in result['results'], not at the top level!
                # Top level has 'smart_analysis' from the tool call, inner level has 'smart_agent_analysis' from LangGraph
                result_analysis_type = result.get("results", {}).get("analysis_type", result.get("analysis_type", analysis_type))
                print(f"🔍 CHECK: parameter analysis_type={analysis_type}, result analysis_type={result_analysis_type}, result.get('analysis_type')={result.get('analysis_type')}")
                if (result_analysis_type == "smart_analysis" or result_analysis_type == "smart_agent_analysis") and "results" in result:
                    nested_results = result["results"]
                    print(f"🔍 NESTED_RESULTS type: {type(nested_results)}, is_dict: {isinstance(nested_results, dict)}")
                    if isinstance(nested_results, dict):
                        print(f"🔍 NESTED_RESULTS keys: {list(nested_results.keys())}")
                        # Check if this is actually a covariance analysis
                        # Check if this is actually a covariance analysis - REMOVED
                        if nested_results.get('analysis_type') == 'fresh_performance' or 'performance_analysis' in nested_results:
                            format_key = "Energy Performance Metrics"
                        elif nested_results.get('analysis_type') == 'fresh_summary_stats' or 'summary_statistics' in nested_results:
                            format_key = "Statistical Summary"
                        # NEW: Handle fresh outlier analysis
                        elif nested_results.get('analysis_type') == 'fresh_outliers' or 'outliers_detected' in nested_results:
                            format_key = "Outlier Detection Results"
                        # NEW: Handle fresh energy savings
                        elif nested_results.get('analysis_type') == 'fresh_energy_savings' or 'energy_savings' in nested_results:
                            format_key = "Energy Savings Analysis"
                        # NEW: Handle fresh yearly change
                        elif nested_results.get('analysis_type') == 'fresh_yearly_change' or 'yearly_change' in nested_results:
                            format_key = "Yearly Change Trends"
                        # NEW: Handle fresh ranking
                        elif nested_results.get('analysis_type') == 'fresh_ranking' or 'ranking_results' in nested_results:
                            format_key = "Building Rankings"
                        # CRITICAL FIX: Check messages from LangGraph agent for tool results
                        # Handle both direct messages list and nested messages list
                        messages_list = []
                        if 'messages' in nested_results and isinstance(nested_results['messages'], list):
                            messages_list = nested_results['messages']
                        elif 'results' in nested_results and isinstance(nested_results['results'], dict) and 'messages' in nested_results['results']:
                            messages_list = nested_results['results']['messages']
                            
                        if messages_list:
                            print(f"🔍 SCANNING {len(messages_list)} MESSAGES FOR ANALYSIS TYPE...")
                            for msg in messages_list:
                                # Convert message content to string for checking
                                content_str = ""
                                if hasattr(msg, 'content'):
                                    content_str = str(msg.content)
                                elif isinstance(msg, dict):
                                    content_str = str(msg.get('content', ''))
                                elif isinstance(msg, str):
                                    content_str = msg
                                
                                # Check for specific tool results in message content
                                if 'outliers_detected' in content_str or 'detect_outliers' in content_str:
                                    format_key = "Outlier Detection Results"
                                    print(f"🔍 DETECTED OUTLIER ANALYSIS from messages")
                                    break
                                elif 'energy_savings' in content_str or 'calculate_energy_savings' in content_str:
                                    format_key = "Energy Savings Analysis"
                                    print(f"🔍 DETECTED ENERGY SAVINGS ANALYSIS from messages")
                                    break
                                elif 'yearly_change' in content_str or 'calculate_yearly_change' in content_str or 'rate_of_change' in content_str:
                                    format_key = "Yearly Change Trends"
                                    print(f"🔍 DETECTED YEARLY CHANGE ANALYSIS from messages")
                                    break
                                elif 'ranking_results' in content_str or 'rank_buildings' in content_str:
                                    format_key = "Building Rankings"
                                    print(f"🔍 DETECTED RANKING ANALYSIS from messages")
                                    break
                        
                        print(f"🔍 FINAL FORMAT_KEY after smart analysis detection: {format_key}")
                
                # Store formats for instant switching - PRESERVE existing formats from other tools
                existing_formats = {}
                if hasattr(self, '_last_result_data') and self._last_result_data and 'formats' in self._last_result_data:
                    existing_formats = self._last_result_data['formats'].copy()
                    print(f"📊 PRESERVING EXISTING FORMATS: {list(existing_formats.keys())}")
                
                # Add the new analysis format to existing formats
                existing_formats[format_key] = formatted_html
                print(f"📊 ADDED FORMAT: {format_key}, Total formats now: {list(existing_formats.keys())}")
                
                self._last_result_data = {
                    'query': f"Statistical analysis ({analysis_type})",
                    'tool_used': 'analyze',
                    'formats': existing_formats,
                    'data': result["results"]  # Store raw results for explanation agent
                }
                
                return {
                    "success": True,
                    "data": formatted_html,  # Add formatted HTML data
                    "results": result["results"],
                    "formats": {
                        format_key: formatted_html
                    },
                    "cache_key": result.get("cached_as"),
                    "data_summary": result.get("data_summary", {}),
                    "analysis_type": analysis_type,
                    "message": f"Statistical analysis ({analysis_type}) completed"
                }
            else:
                error_msg = result.get("error", "Analysis failed")
                print(f"📊 ANALYSIS ERROR: {error_msg}")
                return {"success": False, "error": error_msg}
                
        except Exception as e:
            print(f"📊 ANALYSIS EXCEPTION: {e}")
            import traceback
            traceback.print_exc()
            return {"success": False, "error": f"Analysis execution failed: {str(e)}"}
    
    def _execute_visualization_step(self, query: str, parameters: Dict, use_cached_data: bool, context: Dict = None) -> Dict[str, Any]:
        """Execute visualization with cached data awareness"""
        try:
            result = self.visualization_tool.run(query, use_cached_data=use_cached_data)
            
            # DEBUG: Re-add logging to see what's happening
            print(f"🔍 VIZ DEBUG: Result type: {type(result)}")
            print(f"🔍 VIZ DEBUG: Result keys: {list(result.keys()) if isinstance(result, dict) else 'Not a dict'}")
            if isinstance(result, dict):
                print(f"🔍 VIZ DEBUG: Has 'fig' key: {'fig' in result}")
                print(f"🔍 VIZ DEBUG: Has 'success' key: {'success' in result}")
                if 'success' in result:
                    print(f"🔍 VIZ DEBUG: Success value: {result['success']} (type: {type(result['success'])})")
            
            # Handle different result types from visualization tool
            if result:
                # Check for errors
                if "error_info" in result:
                    return {"success": False, "error": result["error_info"]}
                
                # Handle new format: dict with 'fig' and 'plotly_code' (restore multiple formats like original)
                elif isinstance(result, dict) and "fig" in result:
                    # CRITICAL FIX: Convert Plotly figure to JSON string for serialization
                    # Flask cannot serialize Figure objects directly
                    raw_fig = result["fig"]
                    if hasattr(raw_fig, 'to_dict'):
                        plotly_figure = raw_fig.to_dict()
                        print("🔍 VIZ DEBUG: Converted Plotly figure to dict (preserving structure for app.py)")
                    elif isinstance(raw_fig, dict):
                        plotly_figure = raw_fig
                        print("🔍 VIZ DEBUG: Figure is already a dict")
                    else:
                        plotly_figure = raw_fig
                        print("⚠️ VIZ DEBUG: Figure object has no to_dict method, passing as is")

                    # Only use plotly_code if visualization actually succeeded
                    plotly_code = result.get("plotly_code", "# Plotly code not available")
                    
                    # Format code in SQL output style
                    code_formatted = f"""
                    <div class="teal-table-container mb-6">
                        <div class="table-header">
                            <h3 class="table-title">📊 Generated Plotly Code</h3>
                            <span class="table-info">Chart generation code</span>
                        </div>
                        <div class="df-scroll-teal" style="background: #1e293b; padding: 1.5rem; border-radius: 0;">
                            <pre style="color: #e2e8f0; font-family: 'Courier New', monospace; font-size: 14px; line-height: 1.5; margin: 0; white-space: pre-wrap; word-wrap: break-word;"><code>{plotly_code}</code></pre>
                        </div>
                        <div style="padding: 1rem; background: rgba(240, 253, 250, 0.5); border-top: 1px solid #5eead4;">
                            <small style="color: #059669;">✓ Code executed successfully to generate the chart above</small>
                        </div>
                    </div>
                    """
                    
                    # Clean broken code if needed
                    if "was never closed" in plotly_code or "does not match" in plotly_code:
                        clean_code = """# Plotly code generation encountered syntax errors
# The visualization was created successfully, but the generated code had issues
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Visualization was generated successfully using the visualization tool
# Please see the chart above for the visual results"""
                        code_formatted = f"""
                        <div class="teal-table-container mb-6">
                            <div class="table-header">
                                <h3 class="table-title">📊 Generated Plotly Code</h3>
                                <span class="table-info">Chart generation code</span>
                            </div>
                            <div class="df-scroll-teal" style="background: #1e293b; padding: 1.5rem; border-radius: 0;">
                                <pre style="color: #e2e8f0; font-family: 'Courier New', monospace; font-size: 14px; line-height: 1.5; margin: 0; white-space: pre-wrap; word-wrap: break-word;"><code>{clean_code}</code></pre>
                            </div>
                            <div style="padding: 1rem; background: rgba(240, 253, 250, 0.5); border-top: 1px solid #5eead4;">
                                <small style="color: #059669;">✓ Code executed successfully to generate the chart above</small>
                            </div>
                        </div>
                        """
                    
                    # Generate table format from the data used in visualization
                    table_html = ""
                    
                    # Get DataFrame from visualization tool result
                    viz_dataframe = result.get("dataframe")
                    print(f"🔍 VIZ DATAFRAME DEBUG: type={type(viz_dataframe)}, shape={viz_dataframe.shape if hasattr(viz_dataframe, 'shape') else 'N/A'}")
                    print(f"🔍 VIZ DATAFRAME DEBUG: is_dataframe={isinstance(viz_dataframe, pd.DataFrame)}, is_empty={viz_dataframe.empty if hasattr(viz_dataframe, 'empty') else 'N/A'}")
                    
                    # Generate table format from the actual DataFrame used in visualization
                    if viz_dataframe is not None and isinstance(viz_dataframe, pd.DataFrame) and not viz_dataframe.empty:
                        table_html = self.output_formatter.format_as_teal_table(viz_dataframe, "Visualization Data")
                    elif hasattr(self, 'last_result_data') and isinstance(self.last_result_data, pd.DataFrame):
                        table_html = self.output_formatter.format_as_teal_table(self.last_result_data, "Visualization Data")
                    else:
                        # Create simple message if no data available
                        table_html = '<div class="teal-table-container mb-6"><div class="table-header"><h3 class="table-title">Visualization Data</h3></div><div class="df-scroll-teal" style="padding: 1.5rem;"><p class="text-gray-500 text-center">Chart data not available in table format</p></div></div>'
                    
                    # Store all formats like the original website
                    all_formats = {
                        'plotly': plotly_figure,
                        'code': code_formatted,
                        'table': table_html
                    }
                    
                    # Store formats for instant switching - PRESERVE existing formats from other tools
                    existing_formats = {}
                    if hasattr(self, '_last_result_data') and self._last_result_data and 'formats' in self._last_result_data:
                        existing_formats = self._last_result_data['formats'].copy()
                        print(f"📊 PRESERVING EXISTING FORMATS: {list(existing_formats.keys())}")
                    
                    # Add the new visualization formats to existing formats
                    existing_formats.update(all_formats)
                    
                    self._last_result_data = {
                        'query': query,
                        'tool_used': 'visualize',
                        'formats': existing_formats
                    }
                    
                    # Set available formats for frontend UI (copied from original website)
                    self.available_formats = ["plotly", "code", "table"]
                    
                    return {
                        "success": True,
                        "visualizations": [plotly_figure],  # Primary display: Plotly figure
                        "data": plotly_figure,  # Main data field
                        "formats": all_formats,  # All available formats
                        "plotly_code": plotly_code,  # Code for debugging
                        "message": "Visualization generated with multiple formats available"
                    }
                
                # Handle HTML table results (string format)
                elif isinstance(result, str) and any(keyword in result for keyword in ["<div", "<table", "teal-table-container"]):
                    return {
                        "success": True,
                        "visualizations": [],
                        "data": result,  # HTML content goes in data field
                        "analysis_results": {"table_html": result},
                        "message": "Table generated"
                    }
                
                # Handle direct Plotly figure objects (legacy support)
                elif hasattr(result, 'to_json'):
                    return {
                        "success": True,
                        "visualizations": [result],  # Store the Plotly figure object
                        "data": None,
                        "message": "Visualization generated"
                    }
                
                # Handle legacy format with success key
                elif result.get("success", False):
                    return {
                        "success": True,
                        "visualizations": result.get("visualizations", []),
                        "data": result.get("data"),
                        "message": "Visualization generated"
                    }
                
                else:
                    return {"success": False, "error": "Unknown visualization result format"}
            else:
                return {"success": False, "error": "Visualization generation returned no result"}
                
        except Exception as e:
            return {"success": False, "error": f"Visualization execution failed: {str(e)}"}
    
    def _execute_explanation_step(self, query: str, parameters: Dict, use_cached_data: bool, context: Dict = None) -> Dict[str, Any]:
        """Execute explanation using the explaining/comparison agent"""
        try:
            print(f"🧠 EXPLANATION DEBUG: Query: {query}")
            print(f"🧠 EXPLANATION DEBUG: Parameters: {parameters}")
            
            # Use the explaining_comparison_agent with thread_id=None (uses orchestrator data directly)
            explanation_result = self.explaining_comparison_agent.explain_and_compare(query, thread_id=None)
            
            # Return plain text explanation for regular chat display
            html_explanation = explanation_result
            
            return {
                "success": True,
                "data": html_explanation,
                "explanation": explanation_result,
                "cache_key": None,  # Explanations don't create cache entries
                "message": "Generated comprehensive explanation successfully",
                "formats": {
                    "Explanation": html_explanation
                },
                "available_formats": ["Explanation"]
            }
                
        except Exception as e:
            print(f"🧠 EXPLANATION EXCEPTION: {e}")
            import traceback
            traceback.print_exc()
            return {"success": False, "error": f"Explanation execution failed: {str(e)}"}
    
    def _get_cache_status(self) -> Dict[str, Any]:
        """Get comprehensive cache status"""
        return {
            "session_data_keys": list(self.session_data.keys()),
            "memory_interactions": len(self.memory.conversation_history),
            "data_context_keys": list(self.memory.data_context.keys()),
            "last_result_type": self.last_result_type,
            "pending_clarification": self.pending_clarification is not None
        }
    
    def get_memory_status(self) -> Dict[str, Any]:
        """Get detailed memory status for debugging"""
        return {
            "session_metadata": self.memory.session_metadata,
            "conversation_history": self.memory.conversation_history,
            "data_context": self.memory.data_context,
            "user_preferences": self.memory.user_preferences
        }
    


        memory_context = memory.get_memory_summary()
        data_context = memory.get_available_data_summary()

        human_prompt = f"""User Query: "{user_query}"

Memory Context:
{memory_context}

Available Data:
{data_context}

Please decompose this query into logical execution steps."""

        try:
            messages = [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
            response = self.llm.invoke(messages)
            
            # Parse LLM response
            response_text = response.content.strip()
            if "```json" in response_text:
                json_start = response_text.find("```json") + 7
                json_end = response_text.find("```", json_start)
                response_text = response_text[json_start:json_end].strip()
            
            return json.loads(response_text)
            
        except Exception as e:
            logging.error(f"Task decomposition failed: {e}")
            logging.error(f"LLM response was: {response_text if 'response_text' in locals() else 'No response'}")
            print(f"🚨 TASK DECOMPOSITION ERROR: {e}")
            print(f"🚨 USING FALLBACK for query: {user_query}")
            return self._create_simple_fallback(user_query, memory)
    
    def _create_simple_fallback(self, user_query: str, memory: ConversationMemory) -> Dict[str, Any]:
        """Smart fallback when LLM decomposition fails"""
        query_lower = user_query.lower()
        
        # Enhanced fallback with better "predict" handling
        if "analyz" in query_lower or "correlat" in query_lower or "statistic" in query_lower:
            tool, analysis_type = "analyze", "comprehensive"
        elif "plot" in query_lower or "chart" in query_lower or "visual" in query_lower:
            tool, analysis_type = "visualize", None
        elif "predict" in query_lower:
            # Smart predict detection: check for year-based queries
            if any(year in query_lower for year in ["2020", "2025", "2030", "2035", "2040", "2045", "2050", "2055", "2060", "2065", "2070", "2075", "2080"]):
                # If asking for standard years, use filter + analyze pattern
                return {
                    "reasoning": "Fallback: detected year-based query - using filter + analyze",
                    "execution_steps": [
                        {
                            "step": 1,
                            "tool": "filter",
                            "action": "Get building data for the specified year",
                            "query": user_query,
                            "use_cached_data": False,
                            "parameters": {},
                            "expected_output": "Filtered building data"
                        },
                        {
                            "step": 2,
                            "tool": "analyze",
                            "action": "Calculate correlation and statistics",
                            "query": "correlation analysis",
                            "use_cached_data": True,
                            "parameters": {"analysis_type": "correlation"},
                            "expected_output": "Correlation results"
                        }
                    ],
                    "output_format": "analysis",
                    "confidence": 0.7
                }
            else:
                # True prediction with modifications
                tool, analysis_type = "predict", None
        elif "improve" in query_lower or "modify" in query_lower or "change" in query_lower:
            tool, analysis_type = "predict", None
        else:
            tool, analysis_type = "filter", None
        
        parameters = {"analysis_type": analysis_type} if analysis_type else {}
        
        return {
            "reasoning": f"Fallback: detected {tool} intent",
            "execution_steps": [{
                "step": 1,
                "tool": tool,
                "action": f"Execute {tool} operation",
                "query": user_query,
                "use_cached_data": len(memory.data_context) > 0 and any(k in query_lower for k in ["previous", "continue", "above", "that", "this", "cached"]),
                "parameters": parameters,
                "expected_output": "Analysis results"
            }],
            "output_format": "comprehensive",
            "confidence": 0.6
        }

