# explaining_comparison_agent.py - Single LLM agent for explaining and comparing analysis results

from typing import Dict, List, Any, Optional, Union
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage
import pandas as pd
import numpy as np
import json
import logging
import html
from datetime import datetime
import sys
import os

# Add parent directory to path to allow importing from prompts
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prompts.prompt_manager import PromptManager

class ExplainingComparisonAgent:
    """
    Single LLM agent for explaining analysis results and comparing retrofit scenarios.
    Uses one comprehensive prompt to handle all explanation types intelligently.
    """
    
    def __init__(self, llm: BaseChatModel, orchestrator=None):
        self.llm = llm
        self.orchestrator = orchestrator
        self.memory = {}  # Store analysis history for context
    
    def explain_and_compare(self, query: str, thread_id: str = None, execution_results: Dict[str, Any] = None) -> str:
        """
        Enhanced entry point for explanations and comparisons with orchestrator integration
        
        Args:
            query: User's question about results, explanations, or comparisons
            thread_id: Thread ID for accessing cached data
            execution_results: data from current execution
            
        Returns:
            Comprehensive explanation/comparison with additional analysis
        """
        print("ilke this is the correct one :D ") #ilke
        try:
            # Gather all available context
            context = self._gather_comprehensive_context(thread_id, execution_results)
            
            # Create comprehensive prompt with all available data
            comprehensive_prompt = self._create_comprehensive_prompt(query, context)
            
            # Single LLM invoke to synthesize everything
            response = self.llm.invoke([{"role": "user", "content": comprehensive_prompt}])
            explanation = response.content.strip()
            
            # Format explanation for teal UI
            formatted_explanation = self._format_explanation_for_teal_ui(query, explanation, context)
            
            # Store in memory for future context
            self._store_in_memory(query, explanation, thread_id)
            
            return formatted_explanation
            
        except Exception as e:
            import traceback
            error_trace = traceback.format_exc()
            logging.error(f"Error in explaining/comparison agent: {e}")
            logging.error(f"Full traceback: {error_trace}")
            
            print(f"❌ EXPLAINING/COMPARISON AGENT ERROR: {e}")
            print(f"❌ EXPLAINING/COMPARISON AGENT TRACEBACK: {error_trace}")
            
            return f"""
            <div class="teal-explanation-container">
                <h3 class="explanation-title">⚠️ Analysis Error</h3>
                <div class="explanation-content">
                    <p>I encountered an issue while analyzing the results. This might be due to:</p>
                    <ul>
                        <li>Data format mismatch between tools</li>
                        <li>Missing cached data from previous operations</li>
                        <li>Tool integration errors</li>
                    </ul>
                    <p><strong>Error details:</strong> {str(e)}</p>
                    <p>Please try running the filter operation again, or ask me a more specific question about the data.</p>
                </div>
            </div>
            """
    
    def _gather_comprehensive_context(self, thread_id: str = None, execution_results: Dict[str, Any] = None) -> Dict[str, Any]:
        """Gather all available context from orchestrator cache, session data, etc."""
        context = {
            "cached_results": None,
            "session_data": None,
            "conversation_history": None,
            "available_formats": [],
            "tool_used": None,
            "data_summary": None
        }
        
        # Method 0: Check execution_results (Highest Priority - Fresh Data)
        if execution_results:
             print(f"🔍 CONTEXT DEBUG: checking execution_results for fresh data")
             if 'analysis_results' in execution_results and execution_results['analysis_results']:
                 context['analysis_results'] = execution_results['analysis_results']
                 print(f"🔍 CONTEXT DEBUG: Found fresh analysis_results in execution_results")
                 
             if 'data' in execution_results:
                 # Check if data is useful (not just boolean or empty)
                 data = execution_results['data']
                 if isinstance(data, dict):
                      # If logic above didn't catch it
                      if not context.get('analysis_results'):
                           context['analysis_results'] = data
                 elif isinstance(data, pd.DataFrame):
                      cached_df = data

        if not self.orchestrator:
            return context
        
        try:
            print(f"🔍 CONTEXT DEBUG: Checking orchestrator for cached data...")
            
            # Try multiple ways to get cached data
            cached_df = None
            if 'cached_df' in locals() and cached_df is not None:
                pass # Already got it from execution_results
            else:
                cached_df = None

            tool_used = None
            
            # Method 1: Check last_result_data (direct DataFrame or Dict from analysis)
            if hasattr(self.orchestrator, 'last_result_data') and self.orchestrator.last_result_data is not None:
                print(f"🔍 CONTEXT DEBUG: Found last_result_data of type: {type(self.orchestrator.last_result_data)}")
                
                data_obj = self.orchestrator.last_result_data
                
                # Check for prediction summary text
                if isinstance(data_obj, dict):
                    if 'summary' in data_obj and isinstance(data_obj['summary'], str):
                        context["prediction_summary"] = data_obj['summary']
                    
                    # Handle raw results - SUMMARIZE IMMEDIATELY, DO NOT STORE RAW
                    # This prevents heavy DataFrames from clogging the agent context
                    if 'raw_result' in data_obj:
                        print(f"🔍 CONTEXT DEBUG: processing raw_result from prediction data")
                        # Process raw result into a summary string immediately
                        processed_summary = self._format_analysis_results_for_prompt(data_obj['raw_result'])
                        if not context.get("prediction_summary"):
                            context["prediction_summary"] = processed_summary
                        else:
                            # Append details if we have both
                            context["prediction_summary"] += "\n\nData Details:\n" + processed_summary
                    else:
                        # For analysis results (not prediction raw_result), check if it's a huge dict
                        # If it is (e.g. contains 'results' with heavy data), try to summarize
                        context["analysis_results"] = data_obj # Temporarily assign, will be formatted later
                        
                    tool_used = getattr(self.orchestrator, 'last_result_type', 'analyze')
                
                elif isinstance(data_obj, pd.DataFrame):
                    cached_df = data_obj
                    tool_used = getattr(self.orchestrator, 'last_result_type', 'unknown')
            
            # Method 2: Check _last_result_data (structured format with metadata)
            if hasattr(self.orchestrator, '_last_result_data') and self.orchestrator._last_result_data is not None:
                last_result = self.orchestrator._last_result_data
                
                # Extract query context if available
                if 'query' in last_result:
                    context["prior_query"] = last_result['query']
                
                tool_used = last_result.get('tool_used', tool_used)
                context["available_formats"] = list(last_result.get('formats', {}).keys())
                
                formats = last_result.get('formats', {})
                
                # Get summary if we missed it
                if 'summary' in formats and not context.get("prediction_summary"):
                    context["prediction_summary"] = formats['summary']
                
                # Get dataframe only if we don't have it yet
                if cached_df is None and 'dataframe' in formats and isinstance(formats['dataframe'], pd.DataFrame):
                    cached_df = formats['dataframe']
                
                # Get analysis results if we missed them
                if tool_used == 'analyze' and not context.get("analysis_results"):
                     if 'data' in last_result and isinstance(last_result['data'], dict):
                        context["analysis_results"] = last_result['data']
            
            context["tool_used"] = tool_used
            
            # Set Data Summary and include cached DataFrame for data-specific queries
            if cached_df is not None and isinstance(cached_df, pd.DataFrame):
                # Generate summary string
                context["data_summary"] = self._summarize_dataframe(cached_df)
                # Include the actual DataFrame for queries that need row-level data access
                context["cached_results"] = cached_df
                print(f"🔍 CONTEXT DEBUG: Generated summary for DataFrame with shape: {cached_df.shape}")
                print(f"🔍 CONTEXT DEBUG: Included full DataFrame in cached_results for row-level access")
            else:
                if context.get("prediction_summary"):
                     context["data_summary"] = "See Prediction Results below."
                else:    
                     context["data_summary"] = "No tabular data available."
            
            # Get session data
            if hasattr(self.orchestrator, 'session_data') and thread_id:
                session_data = self.orchestrator.session_data.get(thread_id, {})
                if session_data:
                    context["session_data"] = {k: f"<{type(v).__name__}>" for k, v in session_data.items()}
            
            # Get recent conversation history
            if hasattr(self.orchestrator, 'conversation_history') and thread_id:
                history = self.orchestrator.conversation_history.get(thread_id, [])
                if history:
                    # Get last few exchanges for context
                    context["conversation_history"] = history[-6:]  # Last 3 exchanges
            
            # Get memory from this agent
            if self.memory:
                context["agent_memory"] = list(self.memory.values())[-3:]  # Last 3 explanations
                
        except Exception as e:
            logging.error(f"Error gathering context: {e}")
        
        # DEBUG: Print gathered context for verification
        print(f"🔍 EXPLANATION CONTEXT GATHERED: {list(context.keys())}")
        if context.get("cached_results") is not None:
             cached_res = context['cached_results']
             if isinstance(cached_res, pd.DataFrame):
                 print(f"🔍 CACHED RESULTS: DataFrame with shape {cached_res.shape}")
             else:
                 print(f"🔍 CACHED RESULTS KEYS: {list(cached_res.keys())}")
        if context.get("analysis_results"):
             print(f"🔍 ANALYSIS RESULTS DATA: {context['analysis_results']}")
        
        return context
    
    def _extract_building_for_prediction(self, query: str) -> str:
        """Extract building ID from query or create a general prediction query"""
        import re
        
        # Look for building ID patterns
        building_match = re.search(r'\b(\d+_\d+(?:_\d+)*)\b', query)
        if building_match:
            building_id = building_match.group(1)
            return f"Predict energy performance for building {building_id} with baseline and TS 825 retrofit scenarios"
        
        # No specific building - create district-wide comparison
        return "Compare baseline energy performance vs TS 825 retrofit scenarios for Bahçelievler district buildings"
    
    def _create_comprehensive_prompt(self, query: str, context: Dict[str, Any]) -> str:
        """Create one comprehensive prompt that handles all explanation scenarios"""
        
        # Build context sections
        context_sections = []
        
        # Recent analysis results metadata
        if context.get("cached_results") is not None:
            tool_used = context.get("tool_used", "unknown")
            available_formats = context.get("available_formats", [])
            context_sections.append(f"""
## RECENT ANALYSIS RESULTS:
- **Tool Used**: {tool_used}
- **Available Formats**: {', '.join(available_formats)}""")
            
            # Add actual DataFrame data for row-level queries if it's a DataFrame
            if isinstance(context.get("cached_results"), pd.DataFrame):
                cached_df = context["cached_results"]
                if any(keyword in query.lower() for keyword in ['unit_id', 'building_id', 'id', 'specific', 'check', 'appears', 'present', 'affected']):
                    # Include sample of actual data for queries that need row-level access
                    if len(cached_df) <= 20:
                        # Small dataset - include all rows
                        data_preview = cached_df.to_string(index=False)
                    else:
                        # Large dataset - include first 10 and last 10 rows with indication of total
                        head_data = cached_df.head(10).to_string(index=False)
                        tail_data = cached_df.tail(10).to_string(index=False)
                        data_preview = f"{head_data}\n... [{len(cached_df) - 20} more rows] ...\n{tail_data}"
                    
                    context_sections.append(f"""
## CACHED FILTER RESULTS DATA:
{data_preview}""")
            
        # Add data summary if available (Now Independent)
        if context.get("data_summary"):
            context_sections.append(f"""
## DATA SUMMARY:
{context["data_summary"]}""")
        
        # Add prediction summary if available (Now Independent)
        if context.get("prediction_summary"):
            context_sections.append(f"""
## PREDICTION RESULTS:
{context["prediction_summary"][:5000]}...""")
        
        # Add visualization info if available (Now Independent)
        if context.get("visualization_info"):
            context_sections.append(f"""
## VISUALIZATION ANALYSIS:
{context["visualization_info"]}""")
        
        # NEW: Add analysis results if available (Now Independent)
        if context.get("analysis_results"):
            # Use smart formatting for analysis results
            results_str = self._format_analysis_results_for_prompt(context["analysis_results"])
            
            context_sections.append(f"""
## STATISTICAL ANALYSIS RESULTS:
{results_str}""")
        
        # Conversation context
        if context.get("conversation_history"):
            recent_exchanges = []
            for msg in context["conversation_history"][-4:]:  # Last 2 exchanges
                role = msg.get('role', 'unknown')
                content = msg.get('content', '')[:150]  # Truncate
                recent_exchanges.append(f"{role}: {content}")
            
            context_sections.append(f"""
## RECENT CONVERSATION:
{chr(10).join(recent_exchanges)}""")
        
        # Agent memory context
        if context.get("agent_memory"):
            memory_items = []
            for mem in context["agent_memory"]:
                memory_items.append(f"- Previous: {mem.get('query', '')[:80]}")
            
            context_sections.append(f"""
## PREVIOUS EXPLANATIONS:
{chr(10).join(memory_items)}""")
        
        # Combine all context
        full_context = "\n".join(context_sections) if context_sections else "No previous analysis results available."
        
        # Create the comprehensive prompt
        prompt = PromptManager.COMPREHENSIVE_EXPLANATION.format(full_context=full_context, query=query)

        return prompt
    
    def _format_analysis_results_for_prompt(self, results: Dict[str, Any]) -> str:
        """Smartly format analysis results for the prompt, prioritizing summary stats over raw lists"""
        try:
            summary_lines = []
            
            # 1. Handle Prediction Results (dict with DataFrames)
            if isinstance(results, dict) and ('baseline_df' in results or 'prediction' in results or 'baseline_prediction' in results):
                summary_lines.append("### Prediction Results Data Summary")
                
                # Baseline Key (standard prediction)
                if 'baseline_df' in results and isinstance(results['baseline_df'], pd.DataFrame):
                    summary_lines.append(f"#### Baseline Scenario")
                    summary_lines.append(self._summarize_dataframe(results['baseline_df']))
                
                # Modified List (standard prediction)
                if 'modified_df_list' in results:
                    mod_list = results['modified_df_list']
                    if isinstance(mod_list, list):
                        for i, df in enumerate(mod_list):
                            if isinstance(df, pd.DataFrame):
                                 summary_lines.append(f"#### Modified Scenario {i+1}")
                                 summary_lines.append(self._summarize_dataframe(df))
                                 
                # Nested Prediction Keys (from other tools)
                if 'baseline_prediction' in results and isinstance(results['baseline_prediction'], dict):
                    if 'heating_df' in results['baseline_prediction']:
                         summary_lines.append(f"#### Baseline Prediction Heating")
                         summary_lines.append(self._summarize_dataframe(results['baseline_prediction']['heating_df']))
            
            # 2. Handle Summary Statistics
            if 'summary_statistics' in results:
                summary_lines.append("### Statistical Summary")
                stats = results['summary_statistics']
                for col, stat_data in stats.items():
                    if isinstance(stat_data, dict):
                        mean_val = stat_data.get('mean', 'N/A')
                        std_val = stat_data.get('std', 'N/A')
                        
                        # Handle Comparison Stats (Scenario-Aware)
                        if 'baseline_mean' in stat_data:
                            base = stat_data.get('baseline_mean')
                            mod = stat_data.get('modified_mean')
                            pct = stat_data.get('percent_change')
                            abs_chg = stat_data.get('absolute_change')
                            
                            summary_lines.append(f"- **{col}**:")
                            summary_lines.append(f"  - Baseline Mean: {base:.2f}")
                            summary_lines.append(f"  - Modified Mean: {mod:.2f}")
                            
                            if isinstance(pct, (int, float)):
                                arrow = "⬇️" if pct < 0 else "⬆️"
                                summary_lines.append(f"  - Change: {arrow} {abs(pct):.1f}% ({abs_chg:.2f} absolute)")
                        elif mean_val != 'N/A':
                            summary_lines.append(f"- **{col}**: Mean={mean_val:.2f}, Std={std_val}")
                        else:
                             # Fallback for generic dict
                            summary_lines.append(f"- **{col}**: {str(stat_data)}")
            
            # 3. Handle Performance Analysis
            if 'performance_analysis' in results:
                summary_lines.append("### Performance Metrics")
                perf = results['performance_analysis']
                if 'metrics' in perf:
                    for metric, value in perf['metrics'].items():
                        summary_lines.append(f"- {metric}: {value}")
            
            # 4. Handle Smart Agent Output
            if 'output' in results and isinstance(results['output'], str):
                 summary_lines.append(f"### Analysis Output\n{results['output']}")

            # 5. Handle Correlation Analysis
            if 'correlations' in results:
                summary_lines.append("### Correlation Analysis Results")
                corrs = results['correlations']
                # Handle nested method (pearson/spearman)
                for method, data in corrs.items():
                    if isinstance(data, dict):
                        summary_lines.append(f"#### {method.capitalize()} Correlations")
                        if 'significant_pairs' in data:
                            pairs = data['significant_pairs']
                            if not pairs:
                                summary_lines.append("No significant correlations found.")
                            else:
                                for pair in pairs:
                                    v1 = pair.get('variable1')
                                    v2 = pair.get('variable2')
                                    val = pair.get('correlation')
                                    strength = pair.get('strength', '')
                                    scenario = pair.get('scenario', 'all')
                                    
                                    # Add scenario info if specific
                                    scenario_str = "" if scenario == 'all' else f" ({scenario})"
                                    summary_lines.append(f"- {v1} vs {v2}: {val:.4f} ({strength}){scenario_str}")

            # 6. Handle Outlier Analysis (Explicit)
            if 'outliers_detected' in results:
                summary_lines.append("### Outlier Analysis Summary")
                outliers = results['outliers_detected']
                
                for col, data in outliers.items():
                    if isinstance(data, dict):
                        count = data.get('count', 0)
                        pct = data.get('percentage', 0)
                        lower = data.get('lower_bound')
                        upper = data.get('upper_bound')
                        min_val = data.get('min_outlier')
                        max_val = data.get('max_outlier')
                        ids = data.get('outlier_ids', [])
                        
                        summary_lines.append(f"- **{col}**: Found {count} outliers ({pct:.1f}%)")
                        if lower is not None and upper is not None:
                             summary_lines.append(f"  - Bounds: < {lower:.2f} or > {upper:.2f}")
                        if min_val is not None:
                            summary_lines.append(f"  - Range: {min_val:.2f} to {max_val:.2f}")
                        if ids:
                            ids_str = ", ".join(map(str, ids[:5]))
                            if len(ids) > 5:
                                ids_str += ", ..."
                            summary_lines.append(f"  - Examples: {ids_str}")

            # 7. Handle Energy Savings (Explicit)
            if 'energy_savings' in results:
                summary_lines.append("### Energy Savings Analysis")
                savings = results['energy_savings']
                
                if 'overall_savings_percentage' in savings:
                    pct = savings['overall_savings_percentage']
                    total = savings.get('total_energy_saved', 0)
                    summary_lines.append(f"- **Overall Savings**: {pct:.1f}%")
                    summary_lines.append(f"- **Total Energy Saved**: {total:,.0f} kWh")
                
                if 'building_level_stats' in savings:
                    stats = savings['building_level_stats']
                    summary_lines.append(f"- **Building Stats**: Mean savings {stats.get('mean', 0):.1f}%, Max {stats.get('max', 0):.1f}%")

            # 8. Handle Yearly Change (Explicit)
            if 'yearly_change' in results:
                summary_lines.append("### Yearly Change Analysis")
                change = results['yearly_change']
                
                if 'average_yearly_change' in change:
                    avg = change['average_yearly_change']
                    summary_lines.append(f"- **Average Yearly Change**: {avg:.2f}%")
                
                if 'trend' in change:
                    summary_lines.append(f"- **Trend**: {change['trend']}")
                
                if 'year_over_year' in change:
                    yoy = change['year_over_year']
                    # Format simplified series for readability
                    if isinstance(yoy, dict):
                         # Sort keys (years)
                         sorted_years = sorted(yoy.keys())
                         # Use first few and last few if too many
                         if len(sorted_years) > 6:
                             display_years = sorted_years[:3] + sorted_years[-3:]
                         else:
                             display_years = sorted_years
                             
                         summary_lines.append("- **Annual Rates**:")
                         for yr in display_years:
                             val = yoy[yr]
                             summary_lines.append(f"  - {yr}: {val:.2f}%")
            
            # 9. Handle Ranking (Explicit)
            if 'results' in results and 'ranking_type' in results:
                summary_lines.append(f"### Ranking Results: {results['ranking_type']}")
                rank_list = results['results']
                if isinstance(rank_list, list):
                     for i, item in enumerate(rank_list):
                         value = item.get('value', 'N/A')
                         scen = item.get('scenario', '')
                         scen_str = f" ({scen})" if scen and scen != 'N/A' else ""
                         
                         id_str = ""
                         if 'building_id' in item:
                             id_str = f"Bldg {item['building_id']}"
                         elif 'unit_id' in item:
                             id_str = f"Unit {item['unit_id']}"
                         
                         summary_lines.append(f"{i+1}. {id_str}: {value:.2f}{scen_str}")

            # 10. Handle District Analysis (Explicit)
            if 'district_analysis' in results:
                 summary_lines.append("### District Level Analysis")
                 dist_data = results['district_analysis']
                 for metric, stats in dist_data.items():
                     if isinstance(stats, dict) and 'summary' in stats:
                         s = stats['summary']
                         summary_lines.append(f"#### {metric}")
                         summary_lines.append(f"- Mean: {s.get('mean', 'N/A'):.2f}")
                         summary_lines.append(f"- Std Dev: {s.get('std', 'N/A'):.2f}")
                         
                         if 'rankings' in stats and 'highest_consumption' in stats['rankings']:
                             high = stats['rankings']['highest_consumption']
                             summary_lines.append(f"- Highest Districts: {', '.join(map(str, list(high.keys())[:3]))}")

            # If any of the handlers produced output, return it
            if summary_lines:
                return "\n".join(summary_lines)
            
            # Fallback for other types
            results_str = str(results)
            if len(results_str) > 2000:
                return results_str[:2000] + "... (truncated)"
            return results_str
            
        except Exception as e:
            print(f"⚠️ Error formatting analysis results: {e}")
            return str(results)[:2000]
    
    def _summarize_dataframe(self, df: pd.DataFrame) -> str:
        """Create a concise summary of a dataframe for context"""
        summary_parts = []
        
        summary_parts.append(f"Dataset: {len(df)} buildings × {len(df.columns)} features")
        
        # Key columns
        energy_cols = [col for col in df.columns if any(pattern in col.lower() 
                      for pattern in ['heat', 'cool', 'energy', 'iod', 'consumption'])]
        if energy_cols:
            summary_parts.append(f"Energy metrics: {energy_cols[:3]}")  # First 3
        
        # Building info columns
        building_cols = [col for col in df.columns if any(pattern in col.lower() 
                        for pattern in ['building', 'type', 'age', 'area', 'id'])]
        if building_cols:
            summary_parts.append(f"Building info: {building_cols[:3]}")  # First 3
        
        # U-value columns
        u_value_cols = [col for col in df.columns if col.lower().startswith('u-') or 'u_' in col.lower()]
        if u_value_cols:
            summary_parts.append(f"U-values: {u_value_cols}")
        
        # Basic statistics for first energy column
        if energy_cols:
            col = energy_cols[0]
            if col in df.columns and df[col].dtype in ['float64', 'int64']:
                mean_val = df[col].mean()
                min_val = df[col].min() 
                max_val = df[col].max()
                summary_parts.append(f"{col}: {min_val:.1f} to {max_val:.1f} (avg: {mean_val:.1f})")
        
        return " | ".join(summary_parts)
    
    def _summarize_plotly_chart(self, fig) -> str:
        """Summarize a Plotly chart for context"""
        summary_parts = []
        
        try:
            if hasattr(fig, 'data') and fig.data:
                summary_parts.append(f"Chart with {len(fig.data)} data series")
                
                # Get chart type from first trace
                if hasattr(fig.data[0], 'type'):
                    chart_type = fig.data[0].type
                    summary_parts.append(f"Type: {chart_type}")
                
                # Get axis labels if available
                if hasattr(fig, 'layout'):
                    layout = fig.layout
                    if hasattr(layout, 'xaxis') and hasattr(layout.xaxis, 'title') and layout.xaxis.title.text:
                        summary_parts.append(f"X-axis: {layout.xaxis.title.text}")
                    if hasattr(layout, 'yaxis') and hasattr(layout.yaxis, 'title') and layout.yaxis.title.text:
                        summary_parts.append(f"Y-axis: {layout.yaxis.title.text}")
                
                # Sample data range from first trace
                if hasattr(fig.data[0], 'y') and fig.data[0].y:
                    y_data = np.array(fig.data[0].y)
                    if len(y_data) > 0:
                        summary_parts.append(f"Data range: {y_data.min():.1f} to {y_data.max():.1f}")
                        
        except Exception as e:
            summary_parts.append("Chart analysis unavailable")
        
        return " | ".join(summary_parts) if summary_parts else "Visualization present"
    
    def _store_in_memory(self, query: str, explanation: str, thread_id: str = None):
        """Store explanation in memory for future context"""
        
        memory_entry = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "explanation": explanation[:300] if len(explanation) > 300 else explanation,  # Truncate
            "thread_id": thread_id
        }
        
        # Store with timestamp as key
        memory_key = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.memory[memory_key] = memory_entry
        
        # Keep only recent entries (last 5)
        if len(self.memory) > 5:
            oldest_key = min(self.memory.keys())
            del self.memory[oldest_key]
    
    def _format_explanation_for_teal_ui(self, query: str, explanation: str, context: Dict[str, Any]) -> str:
        """Format explanation for teal AI chatbox format"""
        
        # Convert markdown formatting to HTML
        formatted_explanation = self._convert_markdown_to_html(explanation)
        
        # Create a teal chatbox similar to user's orange chatbox but for AI (without duplicate avatar)
        teal_chatbox = f'''
<div style="background: linear-gradient(135deg, #14b8a6, #0d9488); color: white; box-shadow: 0 4px 16px rgba(20, 184, 166, 0.2); border-radius: 16px; display: inline-block; max-width: calc(100% - 3.5rem); padding: 1.5rem; margin-left: 0;">
    <div class="text-white leading-relaxed text-lg">
        {formatted_explanation}
    </div>
</div>
'''
        
        return teal_chatbox.strip()
    
    def _convert_markdown_to_html(self, text: str) -> str:
        """Convert markdown to HTML with white text styling for teal background"""
        import html
        import re
        
        # Escape HTML to prevent XSS (but we will re-inject HTML tags)
        # We need to be careful. Better to escape first, then replace markdown patterns.
        safe_text = html.escape(text)
        
        formatted = safe_text
        
        # 1. Bold: **text** -> <strong>text</strong>
        formatted = re.sub(r'\*\*(.*?)\*\*', r'<strong style="color: white; font-weight: 700;">\1</strong>', formatted)
        
        # 2. Italic: *text* -> <em>text</em>
        formatted = re.sub(r'\*(.*?)\*', r'<em style="color: #ccfbf1;">\1</em>', formatted)
        
        # 3. Headers: ### text -> <h4>text</h4>
        # We replace entire lines
        formatted = re.sub(r'^###\s+(.*?)$', r'<h4 style="color: white; font-weight: 700; font-size: 1.1em; margin: 1em 0 0.5em 0; border-bottom: 1px solid rgba(255,255,255,0.3); padding-bottom: 4px;">\1</h4>', formatted, flags=re.MULTILINE)
        formatted = re.sub(r'^##\s+(.*?)$', r'<h3 style="color: white; font-weight: 700; font-size: 1.25em; margin: 1.2em 0 0.6em 0;">\1</h3>', formatted, flags=re.MULTILINE)
        
        # 4. Lists
        # Unordered lists
        # We need to wrap adjacent list items in <ul>...</ul>.
        # Simple approach: Replace - item with <li class="bullet">item</li>
        # Then we can let the browser handle it or try to wrap. 
        # For simplicity in this context, we'll just style the item nicely without <ul> tags if exact nesting isn't critical,
        # OR we can try to do it properly.
        # Let's try a simple block replacement for bullet points
        
        lines = formatted.split('\n')
        new_lines = []
        in_list = False
        
        for line in lines:
            line = line.rstrip()
            stripped = line.strip()
            
            # Bullet points
            if stripped.startswith('- ') or stripped.startswith('• '):
                content = stripped[2:]
                new_lines.append(f'<div style="display: flex; align-items: flex-start; margin-bottom: 4px;"><span style="margin-right: 8px; color: #ccfbf1;">•</span><span>{content}</span></div>')
            # Numbered lists (simple detection)
            elif re.match(r'^\d+\.\s', stripped):
                match = re.match(r'^(\d+)\.\s(.*)', stripped)
                num = match.group(1)
                content = match.group(2)
                new_lines.append(f'<div style="display: flex; align-items: flex-start; margin-bottom: 4px;"><span style="margin-right: 8px; color: #ccfbf1; font-weight: bold;">{num}.</span><span>{content}</span></div>')
            else:
                # Normal line
                if stripped:
                    # Check if it was a header (already processed by regex above?)
                    # The regex above works on the full string, but splitting by newline might mess it up if we iterate?
                    # Actually, regex replacement on 'formatted' string first handles headers.
                    # So here 'line' might already contain <h3>...</h3>.
                    if line.startswith('<h'):
                        new_lines.append(line)
                    else:
                        new_lines.append(f'<p style="margin: 0 0 8px 0;">{line}</p>')
                else:
                    new_lines.append('<br>')
                    
        return '\n'.join(new_lines)
    
    def _format_explanation_content(self, explanation: str, query_lower: str) -> str:
        """Format the explanation content with proper HTML structure"""
        
        # Escape HTML to prevent XSS
        safe_explanation = html.escape(explanation)
        
        # Convert markdown-style formatting to HTML
        formatted = safe_explanation
        
        # Convert **bold** to HTML bold
        import re
        formatted = re.sub(r'\*\*(.*?)\*\*', r'<strong style="color: #0f766e; font-weight: 600;">\1</strong>', formatted)
        
        # Convert *italic* to HTML italic
        formatted = re.sub(r'\*(.*?)\*', r'<em style="color: #0d9488;">\1</em>', formatted)
        
        # Convert bullet points
        lines = formatted.split('\n')
        formatted_lines = []
        in_list = False
        
        for line in lines:
            line = line.strip()
            
            if line.startswith('- ') or line.startswith('• '):
                if not in_list:
                    formatted_lines.append('<ul style="margin: 1rem 0; padding-left: 1.5rem; color: #374151;">')
                    in_list = True
                formatted_lines.append(f'<li style="margin: 0.5rem 0;">{line[2:].strip()}</li>')
            elif line.startswith(('1. ', '2. ', '3. ', '4. ', '5. ')):
                if not in_list:
                    formatted_lines.append('<ol style="margin: 1rem 0; padding-left: 1.5rem; color: #374151;">')
                    in_list = True
                formatted_lines.append(f'<li style="margin: 0.5rem 0;">{line[3:].strip()}</li>')
            else:
                if in_list:
                    list_type = 'ul' if formatted_lines[-1].startswith('<ul') else 'ol'
                    formatted_lines.append(f'</{list_type}>')
                    in_list = False
                
                if line:
                    # Check if it's a heading (starts with ##, ###, etc.)
                    if line.startswith('### '):
                        formatted_lines.append(f'<h4 style="color: #0f766e; font-weight: 600; font-size: 1.1rem; margin: 1.5rem 0 0.5rem 0; border-bottom: 2px solid #5eead4; padding-bottom: 0.25rem;">{line[4:].strip()}</h4>')
                    elif line.startswith('## '):
                        formatted_lines.append(f'<h3 style="color: #0d9488; font-weight: 700; font-size: 1.25rem; margin: 2rem 0 1rem 0;">{line[3:].strip()}</h3>')
                    elif line.startswith('# '):
                        formatted_lines.append(f'<h2 style="color: #0f766e; font-weight: 700; font-size: 1.4rem; margin: 2rem 0 1rem 0;">{line[2:].strip()}</h2>')
                    else:
                        formatted_lines.append(f'<p style="margin: 1rem 0; color: #374151;">{line}</p>')
                else:
                    formatted_lines.append('<br>')
        
        # Close any open list
        if in_list:
            list_type = 'ul' if 'ul' in formatted_lines[-1] else 'ol'
            formatted_lines.append(f'</{list_type}>')
        
        # Add special styling for key metrics
        content = '\n'.join(formatted_lines)
        
        # Highlight energy values and percentages
        content = re.sub(r'(\d+(?:\.\d+)?)\s*(kWh/m²(?:/year)?|W/m²K|%)', 
                        r'<span style="background: #ecfdf5; color: #0f766e; padding: 2px 6px; border-radius: 4px; font-weight: 600;">\1 \2</span>', 
                        content)
        
        # Highlight building IDs
        content = re.sub(r'\b(\d+_\d+(?:_\d+)*)\b', 
                        r'<code style="background: #f0fdfa; color: #0d9488; padding: 2px 4px; border-radius: 3px; font-family: monospace;">\1</code>', 
                        content)
        
        # Add summary box for comparison content
        if any(word in query_lower for word in ['compare', 'comparison', 'vs', 'versus']):
            content = f'''
<div style="background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%); border: 1px solid #5eead4; border-radius: 8px; padding: 1rem; margin-bottom: 1.5rem;">
    <h4 style="color: #0f766e; margin: 0 0 0.5rem 0; font-size: 1rem;">🎯 Comparison Summary</h4>
    <p style="margin: 0; color: #0d9488; font-style: italic;">Analyzing energy performance differences and improvement opportunities</p>
</div>
{content}
'''
        
        return content
    
    def get_memory_summary(self) -> Dict[str, Any]:
        """Get summary of recent explanations for context"""
        
        if not self.memory:
            return {"recent_explanations": [], "summary": "No recent explanations"}
        
        recent = list(self.memory.values())[-5:]  # Last 5 explanations
        
        return {
            "recent_explanations": [
                {
                    "query": entry["query"],
                    "timestamp": entry["timestamp"]
                }
                for entry in recent
            ],
            "summary": f"Provided {len(self.memory)} explanations across different analysis types"
        }