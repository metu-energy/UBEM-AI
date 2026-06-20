import logging
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
import re
import html

class OutputFormatter:
    """
    Handles HTML output generation and formatting for the Intelligent Orchestrator.
    Moves hardcoded HTML out of the main orchestrator class.
    """

    def __init__(self):
        pass

    def create_workflow_summary_format(self, execution_results: Dict[str, Any]) -> str:
        """Create a summary table showing all workflow steps and their results"""
        try:
            html_parts = []
            html_parts.append('''
            <div class="teal-table-container mb-6">
                <div class="table-header">
                    <h3 class="table-title">🔧 Workflow Summary</h3>
                    <p class="table-subtitle">Complete analysis pipeline results</p>
                </div>
                <div class="df-scroll-teal">
                    <table class="df-table">
                        <thead>
                            <tr>
                                <th class="df-header">Step</th>
                                <th class="df-header">Tool</th>
                                <th class="df-header">Action</th>
                                <th class="df-header">Status</th>
                                <th class="df-header">Data Size</th>
                                <th class="df-header">Key Results</th>
                            </tr>
                        </thead>
                        <tbody>
            ''')
            
            # Add each step from execution log
            for log_entry in execution_results.get("execution_log", []):
                step_num = log_entry.get("step", "?")
                tool = log_entry.get("tool", "Unknown")
                action = log_entry.get("action", "No description")
                success = log_entry.get("success", False)
                data_shape = log_entry.get("data_shape", "Unknown")
                
                # Status with color
                status_text = "Success" if success else "Failed"
                status_class = "success" if success else "error"
                
                # Get key results based on tool type
                key_results = self.get_step_key_results(tool, execution_results)
                
                html_parts.append(f'''
                    <tr>
                        <td class="df-cell">{step_num}</td>
                        <td class="df-cell"><strong>{tool.title()}</strong></td>
                        <td class="df-cell">{action}</td>
                        <td class="df-cell"><span class="{status_class}">{status_text}</span></td>
                        <td class="df-cell">{data_shape}</td>
                        <td class="df-cell">{key_results}</td>
                    </tr>
                ''')
            
            html_parts.append('''
                        </tbody>
                    </table>
                </div>
            </div>
            ''')
            
            return ''.join(html_parts)
            
        except Exception as e:
            return f'<div class="error">Error creating workflow summary: {str(e)}</div>'

    def get_step_key_results(self, tool: str, execution_results: Dict[str, Any]) -> str:
        """Get key results summary for each tool type"""
        try:
            if tool == "filter":
                # Check for context usage in metadata (new feature)
                tool_results = execution_results.get("tool_results", {})
                metadata = tool_results.get("metadata", {})
                
                # Also try to get it from execution_log entry if available for this step
                # (This function might be called iterating through logs, but execution_results is the top-level dict)
                # We'll rely on the top-level 'tool_results' if it corresponds to the filter step
                
                if metadata.get("context_used"):
                    values = metadata.get("used_context_values", [])
                    val_str = f" ({', '.join(values)})" if values else ""
                    return f"Filtered using calculated values{val_str}"
                elif metadata.get("sql_query"):
                    # Check for keywords in SQL
                    sql = metadata.get("sql_query", "").lower()
                    if "limit" in sql:
                        return "Filtered top/bottom results"
                    if "avg" in sql or "sum" in sql:
                        return "Filtered by aggregated stats"
                        
                return "Filtered buildings by criteria"
            elif tool == "predict":
                # Look for prediction scenarios
                return "Generated baseline & modified scenarios"
            elif tool == "analyze":
                # Look for analysis type
                analysis_results = execution_results.get("analysis_results", {})
                if isinstance(analysis_results, dict):
                    if 'analysis_type' in analysis_results:
                        return f"Analysis: {analysis_results['analysis_type']}"
                    elif 'summary_statistics' in analysis_results:
                        return "Summary statistics computed"
                return "Statistical analysis completed"
            elif tool == "visualize":
                # Look for visualization type
                visualizations = execution_results.get("visualizations", [])
                if visualizations:
                    return f"Generated {len(visualizations)} visualizations"
                return "Visualization created"
            else:
                return "Operation completed"
        except Exception:
            return "Results available"

    def format_prediction_results_html(self, analysis_results: Dict[str, Any]) -> str:
        """
        Format prediction results table with STRICT filtering.
        Only shows unit_id, building_id, and result columns (heat/iod).
        Excludes all input features.
        """
        try:
            html_parts = []
            
            # Use professional styling
            html_parts.append('''
            <div class="teal-table-container" style="margin: 20px 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
                <div style="background: linear-gradient(135deg, #0d9488 0%, #14b8a6 100%); 
                            color: white; padding: 20px; border-radius: 12px 12px 0 0; margin: 0;">
                    <h3 style="margin: 0; font-size: 18px; font-weight: 600;">
                        Prediction Results
                    </h3>
                    <p style="margin: 8px 0 0 0; opacity: 0.9; font-size: 14px;">
                        Predicted energy demand values
                    </p>
                </div>
                <div class="df-scroll-teal" style="padding: 0;">
            ''')
            
            # Extract DataFrame from results
            df = None
            if 'dataframe' in analysis_results:
                df = analysis_results['dataframe']
            elif 'data' in analysis_results and isinstance(analysis_results['data'], pd.DataFrame):
                df = analysis_results['data']
            elif 'prediction_results' in analysis_results:
                 # Handle nested prediction results (e.g. from prediction tool)
                 pred_data = analysis_results['prediction_results']
                 if isinstance(pred_data, dict):
                     # Try to concat heating and iod if available
                     dfs = []
                     if 'heating_df' in pred_data and isinstance(pred_data['heating_df'], pd.DataFrame):
                         dfs.append(pred_data['heating_df'])
                     if 'iod_df' in pred_data and isinstance(pred_data['iod_df'], pd.DataFrame):
                         # Merge logic might be needed here, or just stack/display separately
                         # For now let's prioritize heating or the first one found
                         if not dfs: # If only IOD
                             dfs.append(pred_data['iod_df'])
                         elif not pred_data['iod_df'].empty:
                             # Ideally we merge on unit_id/building_id
                             # But simpler to just use heating for now if complex merge needed
                             pass
                     
                     if dfs:
                         df = dfs[0]

            if df is not None and not df.empty:
                # STRICT FILTERING
                # Keep unit_id, building_id
                cols_to_keep = []
                if 'unit_id' in df.columns:
                    cols_to_keep.append('unit_id')
                if 'building_id' in df.columns:
                    cols_to_keep.append('building_id')
                
                # Keep only result columns (ending in _heat or _iod)
                result_cols = [col for col in df.columns if str(col).endswith('_heat') or str(col).endswith('_iod')]
                # Sort result columns for better timeline view
                result_cols.sort()
                
                cols_to_keep.extend(result_cols)
                
                # Filter DataFrame
                display_df = df[cols_to_keep].copy()

                # Format numeric columns to 2 decimal places
                for col in display_df.columns:
                    if pd.api.types.is_float_dtype(display_df[col]):
                         display_df[col] = display_df[col].apply(lambda x: f"{x:.2f}" if pd.notna(x) else x)
                
                # Convert to HTML table with styling
                table_html = display_df.to_html(classes='df-table', index=False, border=0, escape=False)
                
                # Inject custom styles into the standard pandas HTML output
                table_html = table_html.replace('<table border="0" class="dataframe df-table">', 
                                              '<table style="width: 100%; border-collapse: collapse; margin: 0; background: white;">')
                table_html = table_html.replace('<thead>', '<thead style="background: #f0fdfa; position: sticky; top: 0; z-index: 10;">')
                table_html = table_html.replace('<th>', '<th style="padding: 12px 16px; text-align: left; font-weight: 600; color: #0f766e; border-bottom: 2px solid #5eead4; white-space: nowrap;">')
                table_html = table_html.replace('<td>', '<td style="padding: 10px 16px; border-bottom: 1px solid #f0fdfa; color: #334155;">')
                table_html = table_html.replace('<tr style="text-align: right;">', '<tr>') # fix pandas default alignment
                
                html_parts.append(table_html)
            else:
                html_parts.append('<div style="padding: 20px; text-align: center; color: #64748b;">No prediction results data available to display.</div>')
            
            html_parts.append('</div></div>')
            return ''.join(html_parts)
            
        except Exception as e:
            return f'<div class="teal-table-container"><div class="table-header"><h3 class="table-title">Format Error</h3></div><div class="df-scroll-teal"><p class="p-4 text-red-600">Error formatting prediction results: {str(e)}</p></div></div>'

    def format_analysis_results_as_html(self, analysis_results: Dict[str, Any]) -> str:
        """Format analysis results as HTML for display"""
        try:
            if not analysis_results:
                return '<div class="teal-table-container"><div class="table-header"><h3 class="table-title">Analysis Results</h3></div><div class="df-scroll-teal"><p class="p-4 text-gray-500">No analysis results to display</p></div></div>'
            
            print(f"📊 HTML FORMATTER: Received analysis_results keys: {list(analysis_results.keys())}")
            if 'analysis_type' in analysis_results:
                print(f"📊 HTML FORMATTER: Analysis type: {analysis_results['analysis_type']}")
            
            html_parts = []
            
            # Handle smart_analysis agent results - PRIORITIZE FRESH RESULTS
            # Check for ANY fresh analysis results first (highest priority)
            print(f"📊 HTML FORMATTER DEBUG: Keys in analysis_results: {list(analysis_results.keys())}")
            print(f"📊 HTML FORMATTER DEBUG: fresh_results: {analysis_results.get('fresh_results')}")
            print(f"📊 HTML FORMATTER DEBUG: analysis_type: {analysis_results.get('analysis_type')}")
            
            if analysis_results.get('fresh_results') == True:
                analysis_type = analysis_results.get('analysis_type', '')
                print(f"📊 HTML FORMATTER: Found fresh results of type: {analysis_type}")
                
                # CRITICAL: Separate prediction results from summary
                if analysis_type == 'prediction_results':
                    # If the user specifically asked for "prediction results" (table view)
                    # We ONLY return the table, no summary text below it
                    return self.format_prediction_results_html(analysis_results)
                
                elif analysis_type == 'fresh_correlation':
                    return self.format_standard_correlation_html(analysis_results)
                elif analysis_type == 'fresh_summary_stats':
                    print(f"🔍 HTML FORMATTER: Processing fresh_summary_stats")
                    return self.format_summary_stats_html(analysis_results)
                elif analysis_type == 'fresh_performance':
                    return self.format_performance_html(analysis_results)
                elif analysis_type == 'fresh_outliers' or 'outliers_detected' in analysis_results:
                    return self.format_outlier_analysis_html(analysis_results)
                elif analysis_type == 'fresh_energy_savings':
                    return self.format_energy_savings_html(analysis_results)
                elif analysis_type == 'fresh_yearly_change' or analysis_type == 'yearly_rate_of_change' or 'rate_of_change' in analysis_results or (isinstance(analysis_results.get('fresh_analysis'), dict) and analysis_results['fresh_analysis'].get('analysis_type') == 'yearly_rate_of_change'):
                    return self.format_yearly_change_html(analysis_results)
                elif analysis_type == 'fresh_ranking':
                    return self.format_ranking_html(analysis_results)
                else:
                    return self.format_generic_analysis_html(analysis_results)
            
            # Check for fresh standard correlation results from both_correlation_methods (legacy)
            if 'pearson_correlation' in analysis_results and 'spearman_correlation' in analysis_results:
                print("📊 HTML FORMATTER: Found fresh standard correlation data at top level")
                return self.format_standard_correlation_html(analysis_results)
            
            # NEW: Explicitly check for outlier analysis in messages (smart agent)
            # This handles cases where fresh_results tag might be missing but the content allows for outlier formatting
            messages_list = []
            if 'messages' in analysis_results and isinstance(analysis_results['messages'], list):
                messages_list = analysis_results['messages']
            elif 'results' in analysis_results and isinstance(analysis_results['results'], dict) and 'messages' in analysis_results['results']:
                messages_list = analysis_results['results']['messages']
                
            if messages_list:
                # Iterate REVERSE to find the most recent/final result first
                # (Avoids matching System Prompts at the beginning)
                for msg in reversed(messages_list):
                    content_str = ""
                    if hasattr(msg, 'content'):
                        content_str = str(msg.content)
                    elif isinstance(msg, dict):
                        content_str = str(msg.get('content', ''))
                    
                    # Check for indicators of specific analysis types in the content
                    if 'outliers_detected' in content_str:
                        print("📊 HTML FORMATTER: Detected outlier analysis in messages, using outlier formatter")
                        return self.format_outlier_analysis_html(analysis_results)
                    
                    # Removed 'calculate_energy_savings' check as it matches system prompts
                    elif 'energy_savings' in content_str or 'overall_reduction' in content_str:
                        print("📊 HTML FORMATTER: Detected energy savings in messages, using savings formatter")
                        return self.format_energy_savings_html(analysis_results)
                        
                    elif 'ranking_results' in content_str or 'rank_buildings' in content_str:
                        print("📊 HTML FORMATTER: Detected ranking results in messages, using ranking formatter")
                        return self.format_ranking_html(analysis_results)
                    
                    elif 'yearly_change' in content_str or 'rate_of_change' in content_str:
                        print("📊 HTML FORMATTER: Detected yearly change in messages, using yearly change formatter")
                        return self.format_yearly_change_html(analysis_results)

            # Also check for top-level scenario_results from enhanced smart analysis (lower priority)
            if 'scenario_results' in analysis_results and 'scenarios_analyzed' in analysis_results:
                print("📊 HTML FORMATTER: Found scenario correlation data at top level")
                return self.format_scenario_correlation_html(analysis_results)
            
            # Check for smart analysis types (both names used in different contexts)
            if (analysis_results.get('analysis_type') == 'smart_analysis' or 
                analysis_results.get('analysis_type') == 'smart_agent_analysis'):
                
                # Handle nested results if present, otherwise treat analysis_results as the container
                if 'results' in analysis_results:
                    nested_results = analysis_results['results']
                else:
                    nested_results = analysis_results
                
                agent_results = nested_results
                
                # Check for nested results structure (dict within dict)
                if isinstance(nested_results, dict):
                    if 'results' in nested_results:
                        agent_results = nested_results['results']
                    
                    # CRITICAL FIX: Handle list of messages from LangGraph agent
                    if 'messages' in nested_results and isinstance(nested_results['messages'], list):
                        messages = nested_results['messages']
                        # Get the last message which should contain the final answer
                        if messages:
                            last_msg = messages[-1]
                            content = ""
                            if hasattr(last_msg, 'content'):
                                content = last_msg.content
                            elif isinstance(last_msg, dict):
                                content = last_msg.get('content', '')
                            elif isinstance(last_msg, str):
                                # Check if it looks like a message string representation
                                if "content='" in last_msg:
                                    import re
                                    match = re.search(r"content='(.*?)'", last_msg, re.DOTALL)
                                    if match:
                                        content = match.group(1)
                                        # Unescape newlines
                                        content = content.replace('\\n', '\n')
                                else:
                                    content = last_msg

                            if content:
                                # Clean up content if needed
                                html_parts.append('<div class="teal-table-container mb-6">')
                                html_parts.append('<div class="table-header"><h3 class="table-title">🧠 Smart Analysis Report</h3><span class="table-info">AI-Driven Insights</span></div>')
                                html_parts.append('<div class="df-scroll-teal" style="padding: 1.5rem;">')
                                
                                # Convert markdown to HTML (basic)
                                formatted_content = content.replace('\n', '<br>')
                                # bold headers
                                formatted_content = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', formatted_content)
                                # lists
                                formatted_content = formatted_content.replace('*   ', '• ')
                                
                                html_parts.append(f'<div class="mb-4 text-gray-700 leading-relaxed">{formatted_content}</div>')
                                html_parts.append('</div></div>')
                                return ''.join(html_parts)
                
                # Look for actual correlation data in the agent execution
                correlation_data = None
                
                # First, check if tool_results contains any analysis data
                # Handle both top-level tool_results and nested
                tool_results = analysis_results.get('tool_results', {})
                if not tool_results and isinstance(nested_results, dict) and 'tool_results' in nested_results:
                    tool_results = nested_results['tool_results']
                    
                if tool_results:
                    # Check for performance analysis results  
                    if 'performance_analysis' in tool_results:
                        return self.format_performance_html(tool_results)
                    
                    # Check for summary statistics results
                    if 'summary_statistics' in tool_results:
                        return self.format_summary_stats_html(tool_results)
                    
                    # Check for outlier detection results
                    if 'detect_outliers' in tool_results:
                        return self.format_outlier_analysis_html(tool_results['detect_outliers'])
                        
                    # Check for energy savings results
                    if 'calculate_energy_savings' in tool_results:
                        return self.format_energy_savings_html(tool_results['calculate_energy_savings'])
                        
                    # Check for yearly change results
                    if 'calculate_yearly_change' in tool_results:
                        return self.format_yearly_change_html(tool_results['calculate_yearly_change'])
                    
                    # Check for correlation data
                    if 'correlation_data' in tool_results:
                        correlation_data = tool_results['correlation_data']
                
                # If we found correlation data, format it properly
                if correlation_data and 'scenario_results' in correlation_data:
                    return self.format_scenario_correlation_html(correlation_data)
                
                # Fallback: display the agent's text output
                if isinstance(agent_results, dict) and 'output' in agent_results and isinstance(agent_results['output'], str):
                    html_parts.append('<div class="teal-table-container mb-6">')
                    html_parts.append('<div class="table-header"><h3 class="table-title">🧠 Smart Analysis Results</h3><span class="table-info">AI-Driven Analysis</span></div>')
                    html_parts.append('<div class="df-scroll-teal" style="padding: 1.5rem;">')
                    
                    # Format the output with basic markdown-like support
                    formatted_output = agent_results["output"].replace('\n', '<br>')
                    html_parts.append(f'<div class="mb-4"><p class="text-gray-700">{formatted_output}</p></div>')
                    
                    html_parts.append('</div></div>')
                    
                    return ''.join(html_parts)
            
            # Handle scenario-aware correlation analysis results (direct format)
            if 'scenario_results' in analysis_results and 'scenarios_analyzed' in analysis_results:
                html_parts.append('<div class="teal-table-container mb-6">')
                html_parts.append('<div class="table-header"><h3 class="table-title">Correlation Analysis</h3><span class="table-info">Baseline vs Modified Scenarios</span></div>')
                html_parts.append('<div class="df-scroll-teal" style="padding: 1.5rem;">')
                
                scenarios = analysis_results.get('scenarios_analyzed', [])
                scenario_results = analysis_results.get('scenario_results', {})
                
                html_parts.append(f'<div class="mb-4"><p class="text-gray-700"><strong>Scenarios Analyzed:</strong> {", ".join(scenarios)}</p>')
                html_parts.append(f'<p class="text-gray-700"><strong>Total Data Points:</strong> {analysis_results.get("total_data_points", "N/A")}</p></div>')
                
                # Process each scenario
                for scenario_name in scenarios:
                    if scenario_name in scenario_results:
                        scenario_data = scenario_results[scenario_name]
                        
                        html_parts.append(f'<div class="mb-6 border-l-4 border-teal-500 pl-4">')
                        html_parts.append(f'<h4 class="font-semibold text-teal-800 mb-2">{scenario_name.title()} Scenario</h4>')
                        html_parts.append(f'<p class="text-sm text-gray-600 mb-2">Data Points: {scenario_data.get("data_points", "N/A")}</p>')
                        
                        # Show significant correlations
                        significant_corrs = scenario_data.get('significant_correlations', [])
                        if significant_corrs:
                            html_parts.append('<div class="mb-3">')
                            html_parts.append(f'<h5 class="font-medium mb-2 text-green-700">Significant Correlations Found ({len(significant_corrs)}):</h5>')
                            html_parts.append('<ul class="space-y-1">')
                            for corr in significant_corrs[:5]:  # Top 5 per scenario
                                html_parts.append(f'<li class="text-sm">• {corr.get("feature", "")} ↔ {corr.get("target", "")}: <strong>{corr.get("correlation", 0):.2f}</strong> (p={corr.get("p_value", 0):.2e})</li>')
                            html_parts.append('</ul></div>')
                        else:
                            html_parts.append('<div class="mb-3">')
                            html_parts.append('<p class="text-sm text-gray-500">No significant correlations found for the specified variables and years.</p>')
                            html_parts.append('</div>')
                        
                        # Show insights
                        insights = scenario_data.get('insights', [])
                        if insights:
                            html_parts.append('<div class="mb-3">')
                            html_parts.append('<h5 class="font-medium mb-2">Insights:</h5>')
                            html_parts.append('<ul class="space-y-1">')
                            for insight in insights:
                                html_parts.append(f'<li class="text-sm text-blue-700">• {insight}</li>')
                            html_parts.append('</ul></div>')
                        
                        # Summary stats
                        summary_stats = scenario_data.get('summary_stats', {})
                        if summary_stats:
                            html_parts.append('<div class="bg-gray-50 p-3 rounded">')
                            html_parts.append(f'<p class="text-xs"><strong>Total Correlations:</strong> {summary_stats.get("total_correlations", 0)}</p>')
                            html_parts.append(f'<p class="text-xs"><strong>Significant Count:</strong> {summary_stats.get("significant_count", 0)}</p>')
                            html_parts.append(f'<p class="text-xs"><strong>Avg Strength:</strong> {summary_stats.get("average_correlation_strength", 0):.2f}</p>')
                            html_parts.append('</div>')
                        
                        html_parts.append('</div>')
                
                html_parts.append('</div></div>')
            
            # Handle traditional correlation analysis results
            # Check for nested correlations key (common in some outputs)
            if 'correlations' in analysis_results and isinstance(analysis_results['correlations'], dict):
                # Merge the nested correlations into the main dict for processing
                analysis_results.update(analysis_results['correlations'])

            if 'pearson' in analysis_results or 'spearman' in analysis_results:
                html_parts.append('<div class="teal-table-container mb-6">')
                html_parts.append('<div class="table-header"><h3 class="table-title">Correlation Analysis Results</h3><span class="table-info">Statistical Analysis</span></div>')
                html_parts.append('<div class="df-scroll-teal" style="padding: 1.5rem;">')
                
                # Process Pearson and Spearman results
                for method in ['pearson', 'spearman']:
                    if method in analysis_results:
                        method_data = analysis_results[method]
                        html_parts.append(f'<div class="mb-4"><h4 class="font-semibold text-teal-800 mb-2">{method.title()} Correlation Analysis</h4>')
                        
                        # Summary statistics
                        if 'summary' in method_data:
                            summary = method_data['summary']
                            html_parts.append('<div class="bg-gray-50 p-3 rounded mb-3">')
                            html_parts.append(f'<p><strong>Total Pairs Tested:</strong> {summary.get("total_pairs_tested", "N/A")}</p>')
                            html_parts.append(f'<p><strong>Significant Pairs Found:</strong> {summary.get("significant_pairs_found", "N/A")}</p>')
                            html_parts.append(f'<p><strong>Average Correlation:</strong> {summary.get("average_absolute_correlation", 0):.2f}</p>')
                            html_parts.append('</div>')
                        
                        # Top correlations
                        if 'significant_correlations' in method_data:
                            correlations = method_data['significant_correlations'][:10]  # Top 10
                            html_parts.append('<div class="mb-3"><h5 class="font-medium mb-2">Top Significant Correlations:</h5>')
                            html_parts.append('<ul class="space-y-1">')
                            for corr in correlations:
                                html_parts.append(f'<li class="text-sm">• {corr.get("variable1", "")} ↔ {corr.get("variable2", "")}: <strong>{corr.get("correlation", 0):.2f}</strong> ({corr.get("significance_level", "")})</li>')
                            html_parts.append('</ul></div>')
                        
                        html_parts.append('</div>')
                
                html_parts.append('</div></div>')
            
            # Handle other analysis types
            elif 'summary_statistics' in analysis_results:
                return self.format_summary_stats_html(analysis_results)
            elif 'performance_analysis' in analysis_results:
                return self.format_performance_html(analysis_results)
            elif 'district_analysis' in analysis_results:
                return self.format_generic_analysis_html(analysis_results)
            elif 'mlp_correlations' in analysis_results or 'mlp_analysis' in analysis_results:
                return self.format_generic_analysis_html(analysis_results)
            elif 'comprehensive_analysis' in analysis_results:
                return self.format_generic_analysis_html(analysis_results)
            
            # Fallback for any analysis results
            if not html_parts:
                html_parts.append('<div class="teal-table-container mb-6">')
                html_parts.append('<div class="table-header"><h3 class="table-title">📈 Analysis Results</h3></div>')
                html_parts.append('<div class="df-scroll-teal" style="padding: 1.5rem;">')
                
                # Format the raw output nicely
                html_parts.append('<div class="text-gray-700 font-mono text-sm whitespace-pre-wrap">')
                
                # Try to format specific keys if present, otherwise dump the whole thing
                formatted_content = []
                
                # Filter out metadata keys
                ignore_keys = ['analysis_type', 'tool_results', 'fresh_results', 'success']
                display_data = {k: v for k, v in analysis_results.items() if k not in ignore_keys}
                
                if not display_data:
                    # If everything was filtered, show everything
                    display_data = analysis_results
                    
                import json
                try:
                    # Try to dump as JSON for structure
                    text_output = json.dumps(display_data, indent=2, default=str)
                    # Clean up json artifacts for better readability if it's just a string or simple list
                    if len(display_data) == 1 and isinstance(list(display_data.values())[0], str):
                         text_output = list(display_data.values())[0]
                except:
                    # Fallback to string representation
                    text_output = str(display_data)
                
                html_parts.append(text_output)
                html_parts.append('</div>')
                html_parts.append('</div></div>')
            
            return '\n'.join(html_parts)
            
        except Exception as e:
            return f'<div class="teal-table-container"><div class="table-header"><h3 class="table-title">Analysis Error</h3></div><div class="df-scroll-teal"><p class="p-4 text-red-600">Error formatting analysis results: {str(e)}</p></div></div>'

    def format_scenario_correlation_html(self, correlation_results: Dict[str, Any]) -> str:
        """Format scenario-aware correlation results as HTML"""
        try:
            html_parts = []
            html_parts.append('<div class="teal-table-container mb-6">')
            html_parts.append('<div class="table-header"><h3 class="table-title">Correlation</h3><span class="table-info">Baseline vs Modified Scenarios</span></div>')
            html_parts.append('<div class="df-scroll-teal" style="padding: 1.5rem;">')
            
            scenarios = correlation_results.get('scenarios_analyzed', [])
            scenario_results = correlation_results.get('scenario_results', {})
            
            html_parts.append(f'<div class="mb-4"><p class="text-gray-700"><strong>Scenarios Analyzed:</strong> {", ".join(scenarios)}</p>')
            html_parts.append(f'<p class="text-gray-700"><strong>Total Data Points:</strong> {correlation_results.get("total_data_points", "N/A")}</p></div>')
            
            # Process each scenario
            for scenario_name in scenarios:
                if scenario_name in scenario_results:
                    scenario_data = scenario_results[scenario_name]
                    
                    html_parts.append(f'<div class="mb-6 border-l-4 border-teal-500 pl-4">')
                    html_parts.append(f'<h4 class="font-semibold text-teal-800 mb-2">{scenario_name.title()} Scenario</h4>')
                    html_parts.append(f'<p class="text-sm text-gray-600 mb-2">Data Points: {scenario_data.get("data_points", "N/A")}</p>')
                    
                    # Show correlations from the scenario analysis  
                    correlations = scenario_data.get('correlations', {})
                    significant_correlations = scenario_data.get('significant_correlations', [])
                    
                    if significant_correlations:
                        # Group correlations by unique pairs to avoid duplicates
                        correlation_pairs = {}
                        
                        for corr in significant_correlations:
                            target = corr.get('target', 'Unknown')
                            feature = corr.get('feature', 'Unknown')
                            method = corr.get('method', 'Pearson')
                            correlation = corr.get('correlation', 0)
                            p_value = corr.get('p_value', 1)
                            strength = corr.get('strength', 'unknown')
                            
                            # Skip self-correlations
                            if feature == target:
                                continue
                            
                            # Create unique pair key (sorted to avoid A↔B vs B↔A duplicates)
                            pair_key = tuple(sorted([feature, target]))
                            
                            if pair_key not in correlation_pairs:
                                correlation_pairs[pair_key] = {'pearson': None, 'spearman': None}
                            
                            correlation_pairs[pair_key][method.lower()] = {
                                'correlation': correlation,
                                'p_value': p_value,
                                'strength': strength
                            }

                        # Split into Primary and Temporal
                        primary_pairs = {}
                        temporal_pairs = {}
                        
                        for pair_key, methods in correlation_pairs.items():
                            var1, var2 = pair_key
                            
                            # Check for temporal pattern (YYYY_suffix vs YYYY_suffix)
                            match1 = re.match(r'^\d{4}_(.+)$', var1)
                            match2 = re.match(r'^\d{4}_(.+)$', var2)
                            
                            is_temporal = False
                            if match1 and match2:
                                # If suffixes match (e.g. both are _iod), it's a temporal pair
                                if match1.group(1) == match2.group(1):
                                    is_temporal = True
                            
                            if is_temporal:
                                temporal_pairs[pair_key] = methods
                            else:
                                primary_pairs[pair_key] = methods
                        
                        # Display Primary Correlations
                        if primary_pairs:
                            html_parts.append('<div class="mb-3">')
                            html_parts.append('<h5 class="font-medium mb-2 text-blue-700">Significant Correlations:</h5>')
                            html_parts.append('<div class="space-y-2">')
                            
                            for (var1, var2), methods in primary_pairs.items():
                                html_parts.append(f'<div class="p-3 bg-teal-50 border-l-4 border-teal-400 rounded text-sm">')
                                html_parts.append(f'<p><strong>{var1} ↔ {var2}:</strong></p>')
                                
                                # Show Pearson if available
                                if methods['pearson']:
                                    pearson_data = methods['pearson']
                                    correlation = pearson_data['correlation']
                                    
                                    # Color code by correlation strength
                                    if abs(correlation) >= 0.7:
                                        color_class = 'text-red-700 font-bold'
                                    elif abs(correlation) >= 0.5:
                                        color_class = 'text-orange-700 font-semibold'
                                    elif abs(correlation) >= 0.3:
                                        color_class = 'text-blue-700'
                                    else:
                                        color_class = 'text-gray-600'
                                    
                                    html_parts.append(f'<p class="ml-2 text-xs"><span class="{color_class}">Pearson: {correlation:.2f}</span> | p-value: {pearson_data["p_value"]:.2e} | Strength: {pearson_data["strength"].title()}</p>')
                                
                                # Show Spearman if available
                                if methods['spearman']:
                                    spearman_data = methods['spearman']
                                    correlation = spearman_data['correlation']
                                    
                                    # Color code by correlation strength
                                    if abs(correlation) >= 0.7:
                                        color_class = 'text-red-700 font-bold'
                                    elif abs(correlation) >= 0.5:
                                        color_class = 'text-orange-700 font-semibold'
                                    elif abs(correlation) >= 0.3:
                                        color_class = 'text-blue-700'
                                    else:
                                        color_class = 'text-gray-600'
                                    
                                    html_parts.append(f'<p class="ml-2 text-xs"><span class="{color_class}">Spearman: {correlation:.2f}</span> | p-value: {spearman_data["p_value"]:.2e} | Strength: {spearman_data["strength"].title()}</p>')
                                
                                html_parts.append('</div>')
                            html_parts.append('</div></div>')

                        # Display Temporal Correlations (Collapsed/Secondary)
                        if temporal_pairs:
                            html_parts.append('<div class="mb-3">')
                            html_parts.append('<div class="p-3 bg-gray-50 border border-gray-200 rounded">')
                            html_parts.append(f'<h5 class="font-medium text-gray-600 text-xs uppercase tracking-wide mb-2">Temporal Correlations ({len(temporal_pairs)})</h5>')
                            html_parts.append('<div class="space-y-1 max-h-40 overflow-y-auto">')
                            
                            for (var1, var2), methods in list(temporal_pairs.items())[:20]: # Limit display
                                # Use Spearman if available, else Pearson
                                method_data = methods['spearman'] if methods['spearman'] else methods['pearson']
                                correlation = method_data['correlation']
                                
                                html_parts.append(f'<div class="text-xs text-gray-500 flex justify-between"><span>{var1} ↔ {var2}</span> <span class="font-mono">{correlation:.2f}</span></div>')
                            
                            if len(temporal_pairs) > 20:
                                html_parts.append(f'<div class="text-xs text-gray-400 italic">...and {len(temporal_pairs)-20} more</div>')
                                
                            html_parts.append('</div></div></div>')
                        
                        if not primary_pairs and not temporal_pairs:
                             html_parts.append('<div class="mb-3 text-gray-500">No significant correlations found.</div>')

                    # Also show all correlations if no significant ones found
                    elif correlations:
                        html_parts.append('<div class="mb-3">')
                        html_parts.append('<h5 class="font-medium mb-2 text-gray-700">📊 All Correlations:</h5>')
                        html_parts.append('<div class="space-y-2">')
                        
                        # Track unique pairs to avoid showing duplicates (A↔B same as B↔A)
                        shown_pairs = set()
                        
                        for target_var, corr_data in correlations.items():
                            for feature, corr_info in corr_data.items():
                                # Skip self-correlations 
                                if feature == target_var:
                                    continue
                                
                                # Create a sorted pair key to avoid duplicates
                                pair_key = tuple(sorted([feature, target_var]))
                                if pair_key in shown_pairs:
                                    continue
                                shown_pairs.add(pair_key)
                                    
                                # Handle the detailed correlation structure with both Pearson and Spearman
                                pearson_corr = corr_info.get('pearson_correlation', 0)
                                pearson_p = corr_info.get('pearson_p_value', 1)
                                pearson_sig = corr_info.get('pearson_significance', 'not_significant')
                                
                                spearman_corr = corr_info.get('spearman_correlation', 0) 
                                spearman_p = corr_info.get('spearman_p_value', 1)
                                spearman_sig = corr_info.get('spearman_significance', 'not_significant')
                                
                                # Show both Pearson and Spearman if they exist
                                if pearson_corr != 0 or spearman_corr != 0:
                                    html_parts.append(f'<div class="p-2 bg-gray-50 rounded text-sm">')
                                    html_parts.append(f'<p><strong>{feature} ↔ {target_var}:</strong></p>')
                                    
                                    # Pearson correlation
                                    pearson_color = 'text-green-700' if pearson_sig == 'significant' else 'text-gray-600'
                                    html_parts.append(f'<p class="ml-2 text-xs"><span class="{pearson_color}">Pearson: {pearson_corr:.2f}</span> (p: {pearson_p:.2e})</p>')
                                    
                                    # Spearman correlation  
                                    spearman_color = 'text-green-700' if spearman_sig == 'significant' else 'text-gray-600'
                                    html_parts.append(f'<p class="ml-2 text-xs"><span class="{spearman_color}">Spearman: {spearman_corr:.2f}</span> (p: {spearman_p:.2e})</p>')
                                    
                                    html_parts.append('</div>')
                        
                        html_parts.append('</div></div>')
                    
                    html_parts.append('</div>')
            
            html_parts.append('</div></div>')
            return ''.join(html_parts)
            
        except Exception as e:
            return f'<div class="teal-table-container"><div class="table-header"><h3 class="table-title">Correlation Format Error</h3></div><div class="df-scroll-teal"><p class="p-4 text-red-600">Error formatting correlation results: {str(e)}</p></div></div>'

    def format_standard_correlation_html(self, correlation_results: Dict[str, Any]) -> str:
        """Format standard Pearson/Spearman correlation results as HTML"""
        try:
            html_parts = []
            
            # Use the professional styling from format_analysis_for_display
            html_parts.append('''
            <div class="teal-table-container" style="margin: 20px 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
                <div style="background: linear-gradient(135deg, #0d9488 0%, #14b8a6 100%); 
                            color: white; padding: 20px; border-radius: 12px 12px 0 0; margin: 0;">
                    <h3 style="margin: 0; font-size: 18px; font-weight: 600;">
                        Correlation Analysis
                    </h3>
                    <p style="margin: 8px 0 0 0; opacity: 0.9; font-size: 14px;">
                        Statistical relationships between variables
                    </p>
                </div>
                <div class="df-scroll-teal" style="padding: 0;">
            ''')
            
            # Check for smart analysis agent correlation data first  
            fresh_data = {}
            if 'tool_results' in correlation_results:
                fresh_data = correlation_results['tool_results'].get('fresh_analysis_data', {})
                
                # Handle error cases from correlation analysis
                if 'error' in fresh_data:
                    error_msg = fresh_data.get('error', 'Unknown correlation analysis error')
                    return f'''
                    <div class="teal-table-container mb-6">
                        <div class="table-header">
                            <h3 class="table-title">Correlation Analysis Error</h3>
                            <span class="table-info">Analysis Failed</span>
                        </div>
                        <div class="df-scroll-teal" style="padding: 1.5rem;">
                            <div class="p-4 bg-red-50 border-l-4 border-red-400 rounded">
                                <p class="text-red-700 font-medium">Analysis Error</p>
                                <p class="text-red-600 mt-2">{error_msg}</p>
                            </div>
                        </div>
                    </div>
                    '''
                
                if fresh_data.get('analysis_type') == 'scenario_aware_correlation':
                    return self.format_scenario_correlation_html(fresh_data)
            
            # Process Pearson correlations (fallback for old format)
            pearson_data = correlation_results.get('pearson_correlation', {})
            spearman_data = correlation_results.get('spearman_correlation', {})
            
            # Check for multi-scenario format
            if correlation_results.get('multi_scenario') and 'correlations_by_scenario' in correlation_results:
                # Handle multiple scenarios - display each separately
                correlations_by_scenario = correlation_results['correlations_by_scenario']
                scenarios = correlation_results.get('scenarios_analyzed', [])
                
                for scenario_idx, scenario in enumerate(scenarios):
                    if scenario not in correlations_by_scenario:
                        continue
                    
                    scenario_corrs = correlations_by_scenario[scenario]
                    
                    # Add scenario header
                    html_parts.append(f'''
                    <div style="padding: 16px 20px; background: #f0fdfa; border-bottom: 2px solid #14b8a6; margin-top: {20 if scenario_idx > 0 else 0}px;">
                        <h4 style="margin: 0; font-size: 16px; font-weight: 600; color: #0f766e;">
                            Scenario: {scenario}
                        </h4>
                    </div>
                    ''')
                    
                    # Collect correlations for this scenario
                    scenario_all_corrs = []
                    for method_name, method_data in [('Pearson', scenario_corrs.get('pearson', {})), 
                                                      ('Spearman', scenario_corrs.get('spearman', {}))]:
                        if not method_data:
                            continue
                        
                        significant_corrs = method_data.get('significant_pairs', [])
                        for corr in significant_corrs:
                            corr['method'] = method_name
                            scenario_all_corrs.append(corr)
                    
                    if scenario_all_corrs:
                        # Display table for this scenario
                        html_parts.append('''
                        <table style="width: 100%; border-collapse: collapse; margin: 0; background: white;">
                            <thead>
                                <tr style="background: #f8fafc; border-bottom: 2px solid #e2e8f0;">
                                    <th style="padding: 16px 20px; text-align: left; font-weight: 600; color: #2d3748;">Variables</th>
                                    <th style="padding: 16px 20px; text-align: center; font-weight: 600; color: #2d3748;">Method</th>
                                    <th style="padding: 16px 20px; text-align: center; font-weight: 600; color: #2d3748;">Correlation</th>
                                    <th style="padding: 16px 20px; text-align: center; font-weight: 600; color: #2d3748;">Strength</th>
                                </tr>
                            </thead>
                            <tbody>
                        ''')
                        
                        for i, corr in enumerate(scenario_all_corrs):
                            row_bg = "#ffffff" if i % 2 == 0 else "#f7fafc"
                            correlation = corr.get('correlation', 0)
                            p_value = corr.get('p_value', 1)
                            strength = corr.get('strength', 'unknown')
                            method = corr.get('method', 'Unknown')
                            var1 = corr.get('variable1', 'Unknown')
                            var2 = corr.get('variable2', 'Unknown')
                            
                            # Color code by strength
                            if abs(correlation) >= 0.7:
                                color_class = '#10b981'
                            elif abs(correlation) >= 0.5:
                                color_class = '#3b82f6'
                            else:
                                color_class = '#64748b'
                            
                            html_parts.append(f'''
                            <tr style="background: {row_bg}; border-bottom: 1px solid #e2e8f0;">
                                <td style="padding: 12px 16px;">
                                    <strong>{var1} ↔ {var2}</strong>
                                </td>
                                <td style="padding: 12px 16px; text-align: center;">
                                    <span style="background: #e0f2fe; color: #0369a1; padding: 4px 8px; border-radius: 4px; font-size: 12px;">{method}</span>
                                </td>
                                <td style="padding: 12px 16px; text-align: center;">
                                    <span style="font-weight: 600; color: {color_class};">{correlation:.2f}</span>
                                    <div style="font-size: 10px; color: #64748b;">p={p_value:.3e}</div>
                                </td>
                                <td style="padding: 12px 16px; text-align: center;">
                                    <span style="color: {color_class}; font-weight: 500; text-transform: capitalize;">{strength}</span>
                                </td>
                            </tr>
                            ''')
                        
                        html_parts.append('</tbody></table>')
                    else:
                        html_parts.append('<div style="padding: 20px; text-align: center; color: #64748b;">No significant correlations found for this scenario.</div>')
                
                html_parts.append('</div></div>')
                return ''.join(html_parts)
            
            # Check for nested 'correlations' key (new structure from calculate_correlations)
            correlations = None
            if 'correlations' in correlation_results:
                correlations = correlation_results['correlations']
            elif 'correlations' in fresh_data:
                correlations = fresh_data['correlations']
                
            if correlations:
                if 'pearson' in correlations and not pearson_data:
                    pearson_data = correlations['pearson']
                if 'spearman' in correlations and not spearman_data:
                    spearman_data = correlations['spearman']
            
            # Combine results for display
            all_correlations = []
            
            for method_name, method_data in [('Pearson', pearson_data), ('Spearman', spearman_data)]:
                if not method_data:
                    continue
                    
                # Check for significant correlations using either key
                significant_corrs = method_data.get('significant_correlations', [])
                if not significant_corrs:
                    significant_corrs = method_data.get('significant_pairs', [])
                
                for corr in significant_corrs:
                    corr['method'] = method_name
                    all_correlations.append(corr)

            if all_correlations:
                # Split correlations into Primary (Key) and Temporal (Redundant)
                primary_corrs = []
                temporal_corrs = []
                
                for corr in all_correlations:
                    var1 = corr.get('variable1', 'Unknown')
                    var2 = corr.get('variable2', 'Unknown')
                    
                    # Check for temporal pattern (YYYY_suffix vs YYYY_suffix)
                    match1 = re.match(r'^\d{4}_(.+)$', var1)
                    match2 = re.match(r'^\d{4}_(.+)$', var2)
                    
                    is_temporal = False
                    if match1 and match2:
                        # If suffixes match (e.g. both are _iod), it's a temporal pair
                        if match1.group(1) == match2.group(1):
                            is_temporal = True
                    
                    if is_temporal:
                        temporal_corrs.append(corr)
                    else:
                        primary_corrs.append(corr)
                
                # Display Primary Correlations Table
                if primary_corrs:
                    html_parts.append('''
                    <table style="width: 100%; border-collapse: collapse; margin: 0; background: white;">
                        <thead>
                            <tr style="background: #f8fafc; border-bottom: 2px solid #e2e8f0;">
                                <th style="padding: 16px 20px; text-align: left; font-weight: 600; color: #2d3748;">Variables</th>
                                <th style="padding: 16px 20px; text-align: center; font-weight: 600; color: #2d3748;">Method</th>
                                <th style="padding: 16px 20px; text-align: center; font-weight: 600; color: #2d3748;">Correlation</th>
                                <th style="padding: 16px 20px; text-align: center; font-weight: 600; color: #2d3748;">Strength</th>
                                <th style="padding: 16px 20px; text-align: center; font-weight: 600; color: #2d3748;">Scenario</th>
                            </tr>
                        </thead>
                        <tbody>
                    ''')
                    
                    for i, corr in enumerate(primary_corrs):
                        row_bg = "#ffffff" if i % 2 == 0 else "#f7fafc"
                        
                        correlation = corr.get('correlation', 0)
                        p_value = corr.get('p_value', 1)
                        strength = corr.get('strength', 'unknown')
                        scenario = corr.get('scenario', 'Unknown')
                        method = corr.get('method', 'Unknown')
                        
                        var1 = corr.get('variable1', 'Unknown')
                        var2 = corr.get('variable2', 'Unknown')
                            
                        # Color code by strength
                        if abs(correlation) >= 0.7:
                            color_class = 'text-green-700 font-bold'
                        elif abs(correlation) >= 0.5:
                            color_class = 'text-blue-700 font-semibold'
                        else:
                            color_class = 'text-gray-700'
                        
                        # Determine significance badge
                        sig = corr.get('significance', 'moderate')
                        sig_colors = {
                            'very_high': '#10b981',
                            'high': '#3b82f6',
                            'moderate': '#f59e0b'
                        }
                        sig_color = sig_colors.get(sig, '#6b7280')
                        
                        html_parts.append(f'''
                        <tr style="background: {row_bg}; border-bottom: 1px solid #e2e8f0;">
                            <td style="padding: 12px 16px;">
                                <strong>{var1} ↔ {var2}</strong>
                            </td>
                            <td style="padding: 12px 16px; text-align: center;">
                                <span style="background: #e0f2fe; color: #0369a1; padding: 4px 8px; border-radius: 4px; font-size: 12px;">{method}</span>
                            </td>
                            <td style="padding: 12px 16px; text-align: center;">
                                <span class="{color_class}" style="font-weight: 600;">{correlation:.4f}</span>
                                <div style="font-size: 10px; color: #64748b;">p={p_value:.3e}</div>
                            </td>
                            <td style="padding: 12px 16px; text-align: center;">
                                <span style="color: {sig_color}; font-weight: 500; text-transform: capitalize;">{strength}</span>
                            </td>
                            <td style="padding: 12px 16px; text-align: center;">
                                <span style="font-size: 12px; color: #475569;">{scenario}</span>
                            </td>
                        </tr>
                        ''')
                    
                    html_parts.append('</tbody></table>')
                
                # Display Temporal Correlations (Collapsed)
                if temporal_corrs:
                    html_parts.append(f'''
                    <div style="padding: 16px 20px; background: #f8fafc; border-top: 1px solid #e2e8f0;">
                        <h5 style="margin: 0 0 8px 0; font-size: 14px; color: #64748b; font-weight: 600;">
                            Temporal Correlations ({len(temporal_corrs)})
                        </h5>
                        <div style="max-height: 150px; overflow-y: auto; font-size: 12px; color: #64748b;">
                    ''')
                    
                    for corr in temporal_corrs[:20]:
                        correlation = corr.get('correlation', 0)
                        var1 = corr.get('variable1', 'Unknown')
                        var2 = corr.get('variable2', 'Unknown')
                        html_parts.append(f'<div style="margin-bottom: 4px;">{var1} ↔ {var2}: <strong>{correlation:.4f}</strong></div>')
                        
                    if len(temporal_corrs) > 20:
                        html_parts.append(f'<div style="font-style: italic;">... and {len(temporal_corrs) - 20} more</div>')
                        
                    html_parts.append('</div></div>')
            else:
                html_parts.append('<div style="padding: 40px; text-align: center; color: #64748b;">No significant correlations found.</div>')
            
            html_parts.append('</div></div>')
            return ''.join(html_parts)
            
        except Exception as e:
            return f'<div class="teal-table-container"><div class="table-header"><h3 class="table-title">Correlation Format Error</h3></div><div class="df-scroll-teal"><p class="p-4 text-red-600">Error formatting standard correlation results: {str(e)}</p></div></div>'

    def format_summary_stats_html(self, analysis_results: Dict[str, Any]) -> str:
        """Format summary statistics as HTML"""
        try:
            print(f"🔍 HTML FORMATTER: format_summary_stats_html called with keys: {list(analysis_results.keys())}")
            print(f"🔍 HTML FORMATTER: scenario_aware flag: {analysis_results.get('scenario_aware')}")
            print(f"🔍 HTML FORMATTER: has scenarios: {'scenarios' in analysis_results}")
            print(f"🔍 HTML FORMATTER: has comparison: {'comparison' in analysis_results}")
            
            html_parts = []
            
            # Professional Header
            html_parts.append('''
            <div class="teal-table-container" style="margin: 20px 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
                <div style="background: linear-gradient(135deg, #0d9488 0%, #14b8a6 100%); 
                            color: white; padding: 20px; border-radius: 12px 12px 0 0; margin: 0;">
                    <h3 style="margin: 0; font-size: 18px; font-weight: 600;">
                        Statistical Summary
                    </h3>
                    <p style="margin: 8px 0 0 0; opacity: 0.9; font-size: 14px;">
                        Descriptive statistics and distribution analysis
                    </p>
                </div>
                <div class="df-scroll-teal" style="padding: 20px; background: #f8fafc;">
            ''')
            
            # Check for fresh analysis data first
            if 'tool_results' in analysis_results:
                fresh_data = analysis_results['tool_results'].get('fresh_analysis_data', {})
                
                # Check for scenario-aware summary stats
                if fresh_data.get('analysis_type') == 'scenario_aware_summary_stats':
                    return self.format_scenario_summary_stats_html(fresh_data)
                
                # Check for standard summary stats in fresh data
                if 'summary_statistics' in fresh_data:
                    analysis_results = fresh_data  # Use fresh data
            
            # Handle scenario-aware summary stats (direct format)
            if 'scenario_results' in analysis_results and 'scenarios_analyzed' in analysis_results:
                return self.format_scenario_summary_stats_html(analysis_results)
            
            # Handle fresh scenario-aware summary stats
            if analysis_results.get('scenario_aware') and 'scenarios' in analysis_results:
                return self.format_scenario_comparison_html(analysis_results)
            
            # Standard summary stats
            stats_data = analysis_results.get('summary_statistics', {})
            if not stats_data and 'summary' in analysis_results:
                stats_data = analysis_results['summary']
            
            if stats_data:
                # Check for scenario comparison structure (from data_analysis_tool)
                if stats_data.get('analysis_type') == 'scenario_aware_summary' and 'comparison' in stats_data:
                    return self.format_scenario_comparison_html(stats_data)

                # Check if it's a nested dictionary (column -> stats)
                first_key = next(iter(stats_data)) if stats_data else None
                is_nested = isinstance(stats_data.get(first_key), dict) if first_key else False
                
                if is_nested:
                    # Create a professional table for all variables
                    html_parts.append('''
                    <table style="width: 100%; border-collapse: collapse; background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.1);">
                        <thead>
                            <tr style="background: #f1f5f9; border-bottom: 2px solid #e2e8f0;">
                                <th style="padding: 12px 16px; text-align: left; font-weight: 600; color: #475569;">Variable</th>
                                <th style="padding: 12px 16px; text-align: right; font-weight: 600; color: #475569;">Mean</th>
                                <th style="padding: 12px 16px; text-align: right; font-weight: 600; color: #475569;">Median</th>
                                <th style="padding: 12px 16px; text-align: right; font-weight: 600; color: #475569;">Std Dev</th>
                                <th style="padding: 12px 16px; text-align: right; font-weight: 600; color: #475569;">Min</th>
                                <th style="padding: 12px 16px; text-align: right; font-weight: 600; color: #475569;">Max</th>
                                <th style="padding: 12px 16px; text-align: right; font-weight: 600; color: #475569;">Count > Mean</th>
                                <th style="padding: 12px 16px; text-align: right; font-weight: 600; color: #475569;">% > Mean</th>
                            </tr>
                        </thead>
                        <tbody>
                    ''')
                    
                    for i, (col, stats) in enumerate(stats_data.items()):
                        readable_name = self.create_readable_variable_name(col)
                        row_bg = "#ffffff" if i % 2 == 0 else "#f8fafc"
                        
                        html_parts.append(f'''
                        <tr style="background: {row_bg}; border-bottom: 1px solid #f1f5f9;">
                            <td style="padding: 12px 16px; font-weight: 500; color: #334155;">{readable_name}</td>
                            <td style="padding: 12px 16px; text-align: right; font-family: monospace; color: #0f172a;">{stats.get("mean", 0):.2f}</td>
                            <td style="padding: 12px 16px; text-align: right; font-family: monospace; color: #0f172a;">{stats.get("median", 0):.2f}</td>
                            <td style="padding: 12px 16px; text-align: right; font-family: monospace; color: #64748b;">{stats.get("std", 0):.2f}</td>
                            <td style="padding: 12px 16px; text-align: right; font-family: monospace; color: #64748b;">{stats.get("min", 0):.2f}</td>
                            <td style="padding: 12px 16px; text-align: right; font-family: monospace; color: #64748b;">{stats.get("max", 0):.2f}</td>
                            <td style="padding: 12px 16px; text-align: right; font-family: monospace; color: #64748b;">{stats.get("count_above_mean", "N/A")}</td>
                            <td style="padding: 12px 16px; text-align: right; font-family: monospace; color: #64748b;">{stats.get("percent_above_mean", 0):.1f}%</td>
                        </tr>
                        ''')
                    
                    html_parts.append('</tbody></table>')
                else:
                    # Single variable stats or flat structure - Use Cards
                    html_parts.append('<div style="display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 16px;">')
                    
                    for key, value in stats_data.items():
                        if isinstance(value, (int, float)):
                            readable_key = key.replace("_", " ").title()
                            
                            html_parts.append(f'''
                            <div style="background: white; padding: 16px; border-radius: 8px; border: 1px solid #e2e8f0; box-shadow: 0 1px 2px rgba(0,0,0,0.05);">
                                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                                    <span style="font-size: 12px; font-weight: 600; color: #64748b; text-transform: uppercase;">{readable_key}</span>
                                </div>
                                <div style="font-size: 24px; font-weight: 700; color: #0f172a;">
                                    {value:.2f}
                                </div>
                            </div>
                            ''')
                    html_parts.append('</div>')
            else:
                html_parts.append('<div style="text-align: center; padding: 40px; color: #64748b;">No summary statistics available.</div>')
            
            html_parts.append('</div></div>')
            return ''.join(html_parts)
            
        except Exception as e:
            return f'<div class="teal-table-container"><div class="table-header"><h3 class="table-title">Stats Format Error</h3></div><div class="df-scroll-teal"><p class="p-4 text-red-600">Error formatting summary stats: {str(e)}</p></div></div>'

    def format_scenario_comparison_html(self, stats_data: Dict[str, Any]) -> str:
        """Format scenario comparison statistics (Baseline vs Modified)"""
        try:
            html_parts = []
            html_parts.append('<div class="teal-table-container mb-6">')
            html_parts.append('<div class="table-header"><h3 class="table-title">Scenario Comparison</h3><span class="table-info">Baseline vs Modified</span></div>')
            html_parts.append('<div class="df-scroll-teal" style="padding: 1.5rem;">')
            
            comparison = stats_data.get('comparison', {})
            
            if comparison:
                html_parts.append('<table class="df-table">')
                html_parts.append('<thead><tr><th class="df-header">Variable</th><th class="df-header">Baseline Mean</th><th class="df-header">Modified Mean</th><th class="df-header">Change</th><th class="df-header">% Change</th></tr></thead>')
                html_parts.append('<tbody>')
                
                for var, stats in comparison.items():
                    readable_name = self.create_readable_variable_name(var)
                    baseline = stats.get('baseline_mean', 0)
                    modified = stats.get('modified_mean', 0)
                    change = stats.get('absolute_change', 0)
                    pct_change = stats.get('percent_change', 0)
                    
                    # Color code change
                    change_color = "text-green-600" if change < 0 else "text-red-600"
                    
                    html_parts.append(f'<tr><td class="df-cell"><strong>{readable_name}</strong></td>')
                    html_parts.append(f'<td class="df-cell">{baseline:.2f}</td>')
                    html_parts.append(f'<td class="df-cell">{modified:.2f}</td>')
                    html_parts.append(f'<td class="df-cell {change_color}">{change:+.2f}</td>')
                    html_parts.append(f'<td class="df-cell {change_color}">{pct_change:+.2f}%</td></tr>')
                
                html_parts.append('</tbody></table>')
            #else:
            #    html_parts.append('<p class="text-gray-500">No comparison data available.</p>')
            
            # Add detailed statistics for each scenario
            scenarios = stats_data.get('scenarios', {})
            if scenarios:
                html_parts.append('<div class="mt-8">')
                #html_parts.append('<h4 class="text-lg font-semibold text-gray-700 mb-4">Detailed Statistics by Scenario</h4>')
                
                for scenario_name, scenario_stats in scenarios.items():
                    html_parts.append(f'<div class="mb-6">')
                    html_parts.append(f'<h5 class="font-medium text-teal-800 mb-2">{scenario_name}</h5>')
                    
                    html_parts.append('<table class="df-table">')
                    html_parts.append('<thead><tr><th class="df-header">Variable</th><th class="df-header">Mean</th><th class="df-header">Median</th><th class="df-header">Std Dev</th><th class="df-header">Min</th><th class="df-header">Max</th><th class="df-header">Q25</th><th class="df-header">Q75</th></tr></thead>')
                    html_parts.append('<tbody>')
                    
                    for col, stats in scenario_stats.items():
                        readable_name = self.create_readable_variable_name(col)
                        html_parts.append(f'<tr><td class="df-cell"><strong>{readable_name}</strong></td>')
                        html_parts.append(f'<td class="df-cell">{stats.get("mean", 0):.2f}</td>')
                        html_parts.append(f'<td class="df-cell">{stats.get("median", 0):.2f}</td>')
                        html_parts.append(f'<td class="df-cell">{stats.get("std", 0):.2f}</td>')
                        html_parts.append(f'<td class="df-cell">{stats.get("min", 0):.2f}</td>')
                        html_parts.append(f'<td class="df-cell">{stats.get("max", 0):.2f}</td>')
                        html_parts.append(f'<td class="df-cell">{stats.get("q25", 0):.2f}</td>')
                        html_parts.append(f'<td class="df-cell">{stats.get("q75", 0):.2f}</td></tr>')
                    
                    html_parts.append('</tbody></table>')
                    html_parts.append('</div>')
                
                html_parts.append('</div>')

            html_parts.append('</div></div>')
            return ''.join(html_parts)
        except Exception as e:
            return f'<p class="text-red-600">Error formatting scenario comparison: {str(e)}</p>'

    def format_scenario_summary_stats_html(self, analysis_results: Dict[str, Any]) -> str:
        """Format scenario-aware summary statistics"""
        try:
            html_parts = []
            html_parts.append('<div class="teal-table-container mb-6">')
            html_parts.append('<div class="table-header"><h3 class="table-title">Scenario Statistics</h3><span class="table-info">Baseline vs Modified Comparison</span></div>')
            html_parts.append('<div class="df-scroll-teal" style="padding: 1.5rem;">')
            
            scenarios = analysis_results.get('scenarios_analyzed', [])
            scenario_results = analysis_results.get('scenario_results', {})
            
            # Create comparison table
            html_parts.append('<table class="df-table">')
            
            # Header row
            html_parts.append('<thead><tr><th class="df-header">Metric</th>')
            for scenario in scenarios:
                html_parts.append(f'<th class="df-header">{scenario.title()}</th>')
            html_parts.append('</tr></thead>')
            
            html_parts.append('<tbody>')
            
            # Get all metrics (columns) analyzed
            metrics = set()
            for scenario in scenarios:
                if scenario in scenario_results:
                    metrics.update(scenario_results[scenario].keys())
            
            # Filter out non-stat keys
            metrics = {m for m in metrics if isinstance(scenario_results.get(scenarios[0], {}).get(m), dict)}
            
            for metric in sorted(metrics):
                readable_metric = self.create_readable_variable_name(metric)
                
                # Mean row
                html_parts.append(f'<tr><td class="df-cell"><strong>{readable_metric} (Mean)</strong></td>')
                for scenario in scenarios:
                    val = scenario_results.get(scenario, {}).get(metric, {}).get('mean', 0)
                    html_parts.append(f'<td class="df-cell">{val:.2f}</td>')
                html_parts.append('</tr>')
                
                # Max row
                html_parts.append(f'<tr><td class="df-cell" style="padding-left: 20px; color: #666;">Max</td>')
                for scenario in scenarios:
                    val = scenario_results.get(scenario, {}).get(metric, {}).get('max', 0)
                    html_parts.append(f'<td class="df-cell" style="color: #666;">{val:.2f}</td>')
                html_parts.append('</tr>')
            
            html_parts.append('</tbody></table>')
            html_parts.append('</div></div>')
            
            return ''.join(html_parts)
            
        except Exception as e:
            return f'<p class="text-red-600">Error formatting scenario stats: {str(e)}</p>'

    def format_outlier_analysis_html(self, analysis_results: Dict[str, Any]) -> str:
        """Format outlier analysis results as HTML - Simplified Concise Version"""
        try:
            html_parts = []
            html_parts.append('<div class="teal-table-container mb-6">')
            html_parts.append('<div class="table-header"><h3 class="table-title">Outlier Analysis</h3><span class="table-info">Anomaly Detection - Concise Report</span></div>')
            html_parts.append('<div class="df-scroll-teal" style="padding: 1.5rem;">')
            
            # Extract data - Handle both direct format and smart agent message format
            outliers_detected = analysis_results.get('outliers_detected', {})
            method = analysis_results.get('method', 'Unknown')
            
            # If outliers_detected not found at top level check messages (smart agent format)
            messages_list = []
            if 'messages' in analysis_results and isinstance(analysis_results['messages'], list):
                messages_list = analysis_results['messages']
            elif 'results' in analysis_results and isinstance(analysis_results['results'], dict) and 'messages' in analysis_results['results']:
                messages_list = analysis_results['results']['messages']
                
            if not outliers_detected and messages_list:
                print("🔍 FORMATTER: Extracting outliers from smart agent messages (Robust Mode)...")
                for msg in messages_list:
                    # Get content
                    content = msg
                    if hasattr(msg, 'content'): content = msg.content
                    elif isinstance(msg, dict): content = msg.get('content', '')
                    
                    # 1. Content is Dict
                    if isinstance(content, dict):
                        if 'outliers_detected' in content: 
                            outliers_detected = content['outliers_detected']
                            method = content.get('method', method)
                            break
                    
                    # 2. Content is String
                    elif isinstance(content, str) and 'outliers_detected' in content:
                        # Clean markdown code blocks
                        clean_content = content
                        if "```json" in content:
                            try: clean_content = content.split("```json")[1].split("```")[0].strip()
                            except: pass
                        elif "```" in content:
                            try: clean_content = content.split("```")[1].split("```")[0].strip()
                            except: pass
                        
                        # Attempt 1: JSON Parse
                        parsed = None
                        try:
                            import json
                            parsed = json.loads(clean_content)
                        except:
                            # Attempt 2: Regex + AST (for Python dicts or messy JSON)
                            try:
                                import ast
                                import re
                                match = re.search(r'(\{.*\})', clean_content, re.DOTALL)
                                if match:
                                    parsed = ast.literal_eval(match.group(1))
                            except: pass
                            
                        # Check parsed result
                        if parsed and isinstance(parsed, dict):
                            if 'outliers_detected' in parsed:
                                outliers_detected = parsed['outliers_detected']
                                method = parsed.get('method', method)
                                break
                            # Deep search for outliers_detected in parsed keys
                            elif 'tool_results' in parsed and 'outliers_detected' in parsed['tool_results']:
                                outliers_detected = parsed['tool_results']['outliers_detected']
                                method = parsed['tool_results'].get('method', method)
                                break
            
            if not outliers_detected:
                html_parts.append('<div class="p-4 bg-green-50 border-l-4 border-green-400 rounded">')
                html_parts.append('<p class="text-green-700 font-medium">No Outliers Detected</p>')
                html_parts.append('<p class="text-gray-600 mt-1">All data points are within expected ranges.</p>')
                html_parts.append('</div>')
            else:
                for var_name, details in outliers_detected.items():
                    readable_name = self.create_readable_variable_name(var_name)
                    count = details.get('count', 0)
                    percentage = details.get('percentage', 0)
                    lower_bound = details.get('lower_bound', 0)
                    upper_bound = details.get('upper_bound', 0)
                    outlier_ids = details.get('outlier_ids', [])
                    id_type = details.get('id_type', 'index')
                    
                    # Determine label for ID
                    id_label = "ID"
                    if id_type == 'unit_id':
                        id_label = "Unit ID"
                    elif id_type == 'building_id':
                        id_label = "Building ID"
                    elif id_type == 'OBJECTID':
                        id_label = "Object ID"
                    
                    html_parts.append(f'<div class="mb-8 border border-gray-200 rounded-xl overflow-hidden shadow-sm">')
                    
                    # Card Header
                    html_parts.append(f'<div class="bg-gray-50 px-6 py-4 border-b border-gray-200 flex justify-between items-center">')
                    html_parts.append(f'<h4 class="font-bold text-gray-800 text-lg">{readable_name}</h4>')
                    html_parts.append(f'<span class="px-3 py-1 bg-red-100 text-red-700 rounded-full text-xs font-bold uppercase tracking-wide">{count} Outliers Found</span>')
                    html_parts.append('</div>')
                    
                    html_parts.append('<div class="p-6">')
                    
                    # Essential Stats Grid (Zones + Count)
                    html_parts.append('<div class="grid grid-cols-1 md:grid-cols-2 gap-4 mb-6">')
                    html_parts.append(f'<div class="p-4 bg-white border border-gray-100 rounded-lg shadow-sm text-center"><p class="text-xs text-gray-500 uppercase font-bold mb-1">Normal Range (IQR Zone)</p><p class="text-lg font-mono text-gray-800 font-bold">[{lower_bound:.2f}, {upper_bound:.2f}]</p><p class="text-xs text-gray-400">Values outside are outliers</p></div>')
                    html_parts.append(f'<div class="p-4 bg-white border border-gray-100 rounded-lg shadow-sm text-center"><p class="text-xs text-gray-500 uppercase font-bold mb-1">Impact</p><p class="text-lg font-semibold text-gray-700">{percentage:.1f}% of buildings</p><p class="text-xs text-gray-400">Method: {method.upper()}</p></div>')
                    html_parts.append('</div>')
                    
                    # Visualization Button (Removed as per user request)
                    # if outlier_ids:
                    #     ids_str = ','.join(map(str, outlier_ids))
                    #     html_parts.append('<div class="mb-6 flex justify-center">')
                    #     html_parts.append(f'''
                    #     <button onclick="window.parent.postMessage({{type: 'filter_map', ids: [{ids_str}], id_type: '{id_type}'}}, '*')" 
                    #             class="px-6 py-3 bg-gradient-to-r from-teal-600 to-teal-500 text-white rounded-lg hover:from-teal-700 hover:to-teal-600 transition-all shadow-md hover:shadow-lg text-sm font-bold flex items-center transform hover:-translate-y-0.5">
                    #         <span class="mr-2 text-lg"></span> View {len(outlier_ids)} Outliers on 3D Map
                    #     </button>
                    #     ''')
                    #     html_parts.append('</div>')
                    
                    # Simple List of IDs (Concise)
                    if outlier_ids:
                        html_parts.append('<div class="mt-4">')
                        html_parts.append('<h5 class="text-sm font-bold text-gray-700 mb-3 uppercase tracking-wider">Identified Outlier IDs</h5>')
                        
                        # Display as a clean grid of badges or a simple text list if very long
                        if len(outlier_ids) > 50:
                             html_parts.append(f'<div class="p-3 bg-gray-50 rounded text-sm text-gray-600 font-mono break-all">{", ".join(map(str, outlier_ids))}</div>')
                        else:
                            html_parts.append('<div class="flex flex-wrap gap-2">')
                            for oid in outlier_ids:
                                html_parts.append(f'<span class="px-2 py-1 bg-red-50 text-red-700 border border-red-100 rounded font-mono text-sm">{oid}</span>')
                            html_parts.append('</div>')
                            
                        html_parts.append('</div>')
                    
                    html_parts.append('</div></div>')
            
            html_parts.append('</div></div>')
            return ''.join(html_parts)
        except Exception as e:
            return f'<div class="teal-table-container"><div class="table-header"><h3 class="table-title">Outlier Format Error</h3></div><div class="df-scroll-teal"><p class="p-4 text-red-600">Error formatting outlier results: {str(e)}</p></div></div>'


    def format_energy_savings_html(self, analysis_results: Dict[str, Any]) -> str:
        """Format energy savings analysis results as HTML"""
        try:
            html_parts = []
            html_parts.append('''
            <div class="teal-table-container" style="margin: 20px 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
                <div style="background: linear-gradient(135deg, #0d9488 0%, #14b8a6 100%); 
                            color: white; padding: 20px; border-radius: 12px 12px 0 0; margin: 0;">
                    <h3 style="margin: 0; font-size: 18px; font-weight: 600;">
                        Energy Savings
                    </h3>
                    <p style="margin: 8px 0 0 0; opacity: 0.9; font-size: 14px;">
                        Impact analysis of retrofit scenarios
                    </p>
                </div>
                <div class="df-scroll-teal" style="padding: 20px; background: #f8fafc;">
            ''')
            
            overall = analysis_results.get('overall_reduction', {})
            yearly = analysis_results.get('yearly_savings', {})
            period = analysis_results.get('period', 'Unknown Period')
            
            # If data not found at top level check messages (smart agent format)
            if not overall and not yearly:
                messages_list = []
                if 'messages' in analysis_results and isinstance(analysis_results['messages'], list):
                    messages_list = analysis_results['messages']
                elif 'results' in analysis_results and isinstance(analysis_results['results'], dict) and 'messages' in analysis_results['results']:
                    messages_list = analysis_results['results']['messages']
                    
                if messages_list:
                    print("🔍 FORMATTER: Extracting energy savings from smart agent messages...")
                    for msg in messages_list:
                        # Check for tool message content
                        content = None
                        if hasattr(msg, 'content'):
                            content = msg.content
                        elif isinstance(msg, dict):
                            content = msg.get('content', '')
                        elif isinstance(msg, str):
                            content = msg
                        
                        # Try to parse content as dict if it's a string
                        if isinstance(content, str) and 'energy_savings' in content:
                            try:
                                import ast
                                import re
                                match = re.search(r'\{.*\}', content, re.DOTALL)
                                if match:
                                    parsed_content = ast.literal_eval(match.group(0))
                                    if 'energy_savings' in parsed_content:
                                        print("🔍 FORMATTER: Found 'energy_savings' key in parsed message")
                                        savings_data = parsed_content['energy_savings']
                                        overall = savings_data.get('overall_reduction', {})
                                        yearly = savings_data.get('yearly_savings', {})
                                        period = savings_data.get('period', 'Unknown Period')
                                        break
                                    # Sometimes it might be directly in the root of parsed dict
                                    elif 'overall_reduction' in parsed_content:
                                        overall = parsed_content.get('overall_reduction', {})
                                        yearly = parsed_content.get('yearly_savings', {})
                                        period = parsed_content.get('period', 'Unknown Period')
                                        break
                            except Exception as e:
                                print(f"⚠️ FORMATTER: Failed to parse energy savings message: {e}")
                        elif isinstance(content, dict) and ('energy_savings' in content or 'overall_reduction' in content):
                            savings_data = content.get('energy_savings', content)
                            overall = savings_data.get('overall_reduction', {})
                            yearly = savings_data.get('yearly_savings', {})
                            period = savings_data.get('period', 'Unknown Period')
                            break
            
            if overall:
                pct_reduction = overall.get('total_percentage_reduction', 0)
                baseline_mean = overall.get('mean_baseline_over_period', 0)
                modified_mean = overall.get('mean_modified_over_period', 0)
                
                # Hero Card
                html_parts.append(f'''
                <div style="background: white; border-radius: 12px; padding: 24px; text-align: center; box-shadow: 0 4px 6px rgba(0,0,0,0.05); margin-bottom: 24px; border: 1px solid #e2e8f0;">
                    <h4 style="margin: 0 0 16px 0; color: #64748b; font-size: 14px; text-transform: uppercase; letter-spacing: 1px; font-weight: 600;">Total Reduction ({period})</h4>
                    <div style="font-size: 48px; font-weight: 800; color: #059669; line-height: 1; margin-bottom: 8px;">
                        {pct_reduction:.1f}%
                    </div>
                    <div style="font-size: 16px; color: #059669; font-weight: 500;">Average Energy Savings</div>
                    
                    <div style="display: flex; justify-content: center; gap: 32px; margin-top: 24px; padding-top: 24px; border-top: 1px solid #f1f5f9;">
                        <div>
                            <div style="font-size: 12px; color: #64748b; margin-bottom: 4px;">Baseline Avg</div>
                            <div style="font-size: 18px; font-weight: 600; color: #334155;">{baseline_mean:.2f}</div>
                        </div>
                        <div>
                            <div style="font-size: 12px; color: #64748b; margin-bottom: 4px;">Retrofit Avg</div>
                            <div style="font-size: 18px; font-weight: 600; color: #334155;">{modified_mean:.2f}</div>
                        </div>
                    </div>
                </div>
                ''')
            
            if yearly:
                html_parts.append('<h4 style="margin: 0 0 12px 0; font-size: 16px; font-weight: 600; color: #334155;">Yearly Breakdown</h4>')
                html_parts.append('''
                <table style="width: 100%; border-collapse: collapse; background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.1);">
                    <thead>
                        <tr style="background: #f1f5f9; border-bottom: 2px solid #e2e8f0;">
                            <th style="padding: 12px 16px; text-align: left; font-weight: 600; color: #475569;">Year</th>
                            <th style="padding: 12px 16px; text-align: right; font-weight: 600; color: #475569;">Baseline</th>
                            <th style="padding: 12px 16px; text-align: right; font-weight: 600; color: #475569;">Retrofit</th>
                            <th style="padding: 12px 16px; text-align: right; font-weight: 600; color: #475569;">Savings</th>
                        </tr>
                    </thead>
                    <tbody>
                ''')
                
                sorted_years = sorted(yearly.keys())
                for i, year in enumerate(sorted_years):
                    data = yearly[year]
                    row_bg = "#ffffff" if i % 2 == 0 else "#f8fafc"
                    savings = data.get('reduction_percentage', 0)
                    
                    html_parts.append(f'''
                    <tr style="background: {row_bg}; border-bottom: 1px solid #f1f5f9;">
                        <td style="padding: 12px 16px; font-weight: 500; color: #334155;">{year}</td>
                        <td style="padding: 12px 16px; text-align: right; color: #64748b;">{data.get('baseline_mean', 0):.2f}</td>
                        <td style="padding: 12px 16px; text-align: right; color: #64748b;">{data.get('modified_mean', 0):.2f}</td>
                        <td style="padding: 12px 16px; text-align: right; font-weight: 700; color: #059669;">{savings:.1f}%</td>
                    </tr>
                    ''')
                
                html_parts.append('</tbody></table>')
            
            html_parts.append('</div></div>')
            return ''.join(html_parts)
        except Exception as e:
            return f'<div class="teal-table-container"><div class="table-header"><h3 class="table-title">Savings Format Error</h3></div><div class="df-scroll-teal"><p class="p-4 text-red-600">Error formatting energy savings: {str(e)}</p></div></div>'

    def format_yearly_change_html(self, analysis_results: Dict[str, Any]) -> str:
        """Format yearly change analysis results as HTML"""
        try:
            html_parts = []
            html_parts.append('''
            <div class="teal-table-container" style="margin: 20px 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
                <div style="background: linear-gradient(135deg, #0d9488 0%, #14b8a6 100%); 
                            color: white; padding: 20px; border-radius: 12px 12px 0 0; margin: 0;">
                    <h3 style="margin: 0; font-size: 18px; font-weight: 600;">
                        Yearly Trends
                    </h3>
                    <p style="margin: 8px 0 0 0; opacity: 0.9; font-size: 14px;">
                        Rate of change analysis over time
                    </p>
                </div>
                <div class="df-scroll-teal" style="padding: 20px; background: #f8fafc;">
            ''')
            
            # Extract data from fresh_analysis if present (nested structure fix)
            if 'fresh_analysis' in analysis_results and isinstance(analysis_results['fresh_analysis'], dict):
                analysis_results = analysis_results['fresh_analysis']
                
            # Smart agent message fallback if no scenarios found
            if 'scenarios' not in analysis_results and 'average_yearly_change_percent' not in analysis_results:
                messages_list = []
                if 'messages' in analysis_results and isinstance(analysis_results['messages'], list):
                    messages_list = analysis_results['messages']
                elif 'results' in analysis_results and isinstance(analysis_results['results'], dict) and 'messages' in analysis_results['results']:
                    messages_list = analysis_results['results']['messages']
                
                if messages_list:
                    print("🔍 FORMATTER: Extracting yearly change from smart agent messages...")
                    for msg in messages_list:
                        content = None
                        if hasattr(msg, 'content'):
                            content = msg.content
                        elif isinstance(msg, dict):
                             content = msg.get('content', '')
                        elif isinstance(msg, str):
                            content = msg
                        
                        if isinstance(content, str) and ('yearly_change' in content or 'rate_of_change' in content):
                            try:
                                import ast
                                import re
                                match = re.search(r'\{.*\}', content, re.DOTALL)
                                if match:
                                    parsed = ast.literal_eval(match.group(0))
                                    if 'scenarios' in parsed:
                                        analysis_results = parsed
                                        break
                                    elif 'yearly_change' in parsed:
                                        analysis_results = parsed['yearly_change']
                                        break
                            except: pass
                        elif isinstance(content, dict) and 'scenarios' in content:
                             analysis_results = content
                             break
                        elif isinstance(content, dict) and 'yearly_change' in content:
                             analysis_results = content['yearly_change']
                             break

            # Handle scenario-based structure
            scenarios = analysis_results.get('scenarios', {})
            if not scenarios:
                # Fallback for flat structure if any
                avg_change = analysis_results.get('average_yearly_change_percent', 0)
                # ... (rest of fallback logic if needed, but usually it's scenario based now)
            
            for scenario_name, scenario_data in scenarios.items():
                rate_of_change = scenario_data.get('rate_of_change', {})
                yearly_means = scenario_data.get('yearly_means', {})
                
                # Calculate average change
                avg_change = 0
                if rate_of_change:
                    avg_change = sum(rate_of_change.values()) / len(rate_of_change)
                
                # Determine trend styling
                if avg_change > 0.5:
                    trend = "Increasing"
                    color = "#b91c1c" # Red
                    bg = "#fef2f2"
                elif avg_change < -0.5:
                    trend = "Decreasing"
                    color = "#15803d" # Green
                    bg = "#f0fdf4"
                else:
                    trend = "Stable"
                    color = "#374151" # Gray
                    bg = "#f9fafb"
                
                html_parts.append(f'''
                <div style="margin-bottom: 24px;">
                    <h4 style="margin: 0 0 12px 0; font-size: 16px; font-weight: 600; color: #334155;">{scenario_name} Scenario</h4>
                    
                    <div style="background: {bg}; border: 1px solid {color}20; border-radius: 8px; padding: 16px; display: flex; align-items: center; gap: 16px; margin-bottom: 16px;">
                        <div style="background: white; width: 48px; height: 48px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 24px; color: {color}; font-weight: bold; box-shadow: 0 2px 4px rgba(0,0,0,0.05);">
                            
                        </div>
                        <div>
                            <div style="font-size: 14px; font-weight: 600; color: {color}; text-transform: uppercase;">{trend} Trend</div>
                            <div style="font-size: 24px; font-weight: 700; color: #1e293b;">{avg_change:+.2f}% <span style="font-size: 14px; font-weight: 400; color: #64748b;">per year (avg)</span></div>
                        </div>
                    </div>
                    
                    <table style="width: 100%; border-collapse: collapse; background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.1);">
                        <thead>
                            <tr style="background: #f1f5f9; border-bottom: 2px solid #e2e8f0;">
                                <th style="padding: 12px 16px; text-align: left; font-weight: 600; color: #475569;">Period</th>
                                <th style="padding: 12px 16px; text-align: right; font-weight: 600; color: #475569;">Mean Value (kWh/m²)</th>
                                <th style="padding: 12px 16px; text-align: right; font-weight: 600; color: #475569;">Change</th>
                            </tr>
                        </thead>
                        <tbody>
                ''')
                
                # Sort periods
                sorted_periods = sorted(rate_of_change.keys())
                
                for i, period in enumerate(sorted_periods):
                    change = rate_of_change[period]
                    # Extract end year for value lookup
                    end_year_str = period.split('-')[1]
                    end_year_int = int(end_year_str)
                    
                    # Try getting value with both string and int keys to be robust
                    value = yearly_means.get(end_year_str, yearly_means.get(end_year_int, 0))
                    
                    row_bg = "#ffffff" if i % 2 == 0 else "#f8fafc"
                    change_color = "#b91c1c" if change > 0 else "#15803d" if change < 0 else "#4b5563"
                    
                    html_parts.append(f'''
                    <tr style="background: {row_bg}; border-bottom: 1px solid #f1f5f9;">
                        <td style="padding: 12px 16px; font-weight: 500; color: #334155;">{period}</td>
                        <td style="padding: 12px 16px; text-align: right; color: #64748b; font-family: monospace;">{value:.2f}</td>
                        <td style="padding: 12px 16px; text-align: right; font-weight: 600; color: {change_color};">{change:+.2f}%</td>
                    </tr>
                    ''')
                
                html_parts.append('</tbody></table></div>')
            
            html_parts.append('</div></div>')
            return ''.join(html_parts)
        except Exception as e:
            return f'<div class="teal-table-container"><div class="table-header"><h3 class="table-title">Yearly Change Error</h3></div><div class="df-scroll-teal"><p class="p-4 text-red-600">Error formatting yearly change: {str(e)}</p></div></div>'

    def create_readable_variable_name(self, var_name: str) -> str:
        """Convert snake_case variable names to Title Case Readable Names"""
        if not var_name:
            return ""
        
        # Handle special cases
        special_cases = {
            "uwall": "Wall U-Value",
            "uwindow": "Window U-Value",
            "uroof": "Roof U-Value",
            "glazing": "Glazing Ratio",
            "hvac": "HVAC Efficiency",
            "heatset": "Heating Setpoint",
            "coolset": "Cooling Setpoint",
            "cop": "COP",
            "eer": "EER"
        }
        
        lower_name = var_name.lower()
        for key, value in special_cases.items():
            if key in lower_name:
                return value
        
        # Default: replace underscores with spaces and title case
        return var_name.replace("_", " ").title()



    def format_performance_html(self, analysis_results: Dict[str, Any]) -> str:
        """Format energy performance analysis results as HTML"""
        try:
            html_parts = []
            html_parts.append('<div class="teal-table-container mb-6">')
            html_parts.append('<div class="table-header"><h3 class="table-title">Energy Performance</h3><span class="table-info">Efficiency Analysis</span></div>')
            html_parts.append('<div class="df-scroll-teal" style="padding: 1.5rem;">')
            
            # Check for fresh analysis data
            if 'tool_results' in analysis_results:
                fresh_data = analysis_results['tool_results'].get('fresh_analysis_data', {})
                if 'performance_metrics' in fresh_data:
                    analysis_results = fresh_data
            
            metrics = analysis_results.get('performance_metrics', {})
            benchmarks = analysis_results.get('benchmarks', {})
            
            if metrics:
                html_parts.append('<div class="grid grid-cols-1 md:grid-cols-2 gap-6">')
                
                # Metrics card
                html_parts.append('<div class="bg-gray-50 p-4 rounded border border-gray-200">')
                html_parts.append('<h4 class="font-semibold text-teal-800 mb-3">Key Metrics</h4>')
                for key, val in metrics.items():
                    if isinstance(val, (int, float)):
                        html_parts.append(f'<div class="flex justify-between mb-2"><span class="text-gray-600">{self.create_readable_variable_name(key)}:</span> <span class="font-medium">{val:.2f}</span></div>')
                html_parts.append('</div>')
                
                # Benchmarks card
                if benchmarks:
                    html_parts.append('<div class="bg-gray-50 p-4 rounded border border-gray-200">')
                    html_parts.append('<h4 class="font-semibold text-teal-800 mb-3">Benchmarks</h4>')
                    for key, val in benchmarks.items():
                        html_parts.append(f'<div class="flex justify-between mb-2"><span class="text-gray-600">{key}:</span> <span class="font-medium">{val}</span></div>')
                    html_parts.append('</div>')
                
                html_parts.append('</div>')
            
            html_parts.append('</div></div>')
            return ''.join(html_parts)
            
        except Exception as e:
            return f'<p class="text-red-600">Error formatting performance analysis: {str(e)}</p>'

    def format_generic_analysis_html(self, analysis_results: Dict[str, Any]) -> str:
        """Format generic analysis results as HTML"""
        try:
            html_parts = []
            html_parts.append('<div class="teal-table-container mb-6">')
            html_parts.append('<div class="table-header"><h3 class="table-title">Analysis Results</h3><span class="table-info">General Analysis</span></div>')
            html_parts.append('<div class="df-scroll-teal" style="padding: 1.5rem;">')
            
            # Try to display whatever data is available
            for key, value in analysis_results.items():
                if key not in ['analysis_type', 'tool_results', 'fresh_results']:
                    if isinstance(value, dict):
                        html_parts.append(f'<h4 class="font-semibold text-teal-800 mb-2">{self.create_readable_variable_name(key)}</h4>')
                        html_parts.append('<div class="pl-4 mb-4 border-l-2 border-gray-200">')
                        for k, v in value.items():
                            if isinstance(v, (int, float, str)):
                                html_parts.append(f'<p class="mb-1"><span class="text-gray-600">{k}:</span> {v}</p>')
                        html_parts.append('</div>')
                    elif isinstance(value, (int, float, str)):
                        html_parts.append(f'<p class="mb-2"><span class="font-medium">{self.create_readable_variable_name(key)}:</span> {value}</p>')
            
            html_parts.append('</div></div>')
            return ''.join(html_parts)
            
        except Exception as e:
            return f'<p class="text-red-600">Error formatting generic analysis: {str(e)}</p>'

    def rename_columns_for_display(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rename columns to be more readable for display"""
        if df is None or df.empty:
            return df
            
        df_display = df.copy()
        
        # Create mapping for all columns
        rename_map = {}
        for col in df.columns:
            rename_map[col] = self.create_readable_variable_name(col)
            
        return df_display.rename(columns=rename_map)

    def format_numeric_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Format numeric columns to 2-4 decimal places"""
        if df is None or df.empty:
            return df
            
        df_formatted = df.copy()
        
        for col in df_formatted.select_dtypes(include=['float', 'float64']).columns:
            # Check if column has integer-like values
            if df_formatted[col].dropna().apply(lambda x: x.is_integer()).all():
                df_formatted[col] = df_formatted[col].astype(int)
            else:
                # Round to 4 decimal places
                df_formatted[col] = df_formatted[col].round(4)
                
        return df_formatted

    def format_dataframe_with_teal_theme(self, df: pd.DataFrame, title: str = "Data Results", subtitle: str = "Query Results") -> str:
        """Format a DataFrame with the teal theme used in the application"""
        try:
            if df is None or df.empty:
                return f'''
                <div class="teal-table-container">
                    <div class="table-header">
                        <h3 class="table-title">{title}</h3>
                        <span class="table-info">No data available</span>
                    </div>
                    <div class="df-scroll-teal">
                        <p class="p-4 text-gray-500">No results found.</p>
                    </div>
                </div>
                '''
            
            # Use raw string building for performance
            # df.to_html() is extremely slow for large datasets
            
            # Prepare headers
            columns = df.columns
            readable_headers = [self.create_readable_variable_name(col) for col in columns]
            header_html = "<tr>" + "".join([f'<th class="df-header">{h}</th>' for h in readable_headers]) + "</tr>"
            
            # Prepare rows using fast iteration
            # Pre-calculate row styles
            row_bg_even = "#ffffff"
            row_bg_odd = "#f7fafc"
            
            rows = []
            values = df.values
            
            # Identify float columns for formatting
            float_cols_mask = [pd.api.types.is_float_dtype(dtype) for dtype in df.dtypes]
            
            for i, row in enumerate(values):
                row_bg = row_bg_even if i % 2 == 0 else row_bg_odd
                cells = []
                for j, val in enumerate(row):
                    display_val = val
                    if float_cols_mask[j]:
                        if isinstance(val, (float, int)) and not pd.isna(val):
                            display_val = f"{val:.2f}"
                    
                    cells.append(f'<td class="df-cell">{display_val}</td>')
                
                rows.append(f'<tr style="background: {row_bg}; border-bottom: 1px solid #e2e8f0;">{"".join(cells)}</tr>')
            
            table_body = "".join(rows)
            table_html = f'<table class="df-table"><thead>{header_html}</thead><tbody>{table_body}</tbody></table>'
            
            row_msg = f"{len(df)} rows"
            
            # Wrap in teal container
            return f'''
            <div class="teal-table-container mb-6">
                <div class="table-header">
                    <h3 class="table-title">{title}</h3>
                    <span class="table-info">{subtitle} • {row_msg}</span>
                </div>
                <div class="df-scroll-teal">
                    {table_html}
                </div>
            </div>
            '''
            
        except Exception as e:
            return f'<div class="error">Error formatting table: {str(e)}</div>'

    def format_as_teal_table(self, df: pd.DataFrame, title: str = "Data Table") -> str:
        """Helper to format a dataframe as a teal table"""
        return self.format_dataframe_with_teal_theme(df, title=title)

    def generate_html_from_raw_prediction(self, raw_result: dict) -> str:
        """Generate HTML tables from raw prediction result"""
        if not raw_result or not isinstance(raw_result, dict):
            return """
                <div class="teal-table-container">
                    <div class="table-header">
                        <h3 class="table-title">Prediction Results</h3>
                        <span class="table-info">No data available</span>
                    </div>
                    <div class="df-scroll-teal">
                        <div class="p-4">
                            <p class="text-gray-600 mb-2">The prediction query did not generate any results.</p>
                        </div>
                    </div>
                </div>
                """
        
        try:
            # Extract data from raw result
            if isinstance(raw_result, dict):
                baseline_df = raw_result.get('baseline_df')
                modified_dfs = raw_result.get('modified_df_list', [])
                summary_text = raw_result.get('summary', '')
            else:
                baseline_df = None
                modified_dfs = []
                summary_text = 'Prediction completed with some issues.'
            
            # Check if we have any real data
            has_baseline_data = isinstance(baseline_df, pd.DataFrame) and not baseline_df.empty
            has_modified_data = modified_dfs and any(isinstance(df, pd.DataFrame) and not df.empty for df in modified_dfs)
            
            if not has_baseline_data and not has_modified_data and (not summary_text or summary_text == "No summary generated."):
                return """
                    <div class="teal-table-container">
                        <div class="table-header">
                            <h3 class="table-title">Prediction Results</h3>
                            <span class="table-info">No data available</span>
                        </div>
                        <div class="df-scroll-teal">
                            <div class="p-4">
                                <p class="text-gray-600 mb-2">The prediction query did not generate any results.</p>
                            </div>
                        </div>
                    </div>
                    """
            
            # Build HTML result
            blocks = []
            
            # Add summary if available
            # Add summary if available
            if summary_text and summary_text != "No summary generated.":
                # Render using markdown if available, or basic regex fallback
                try:
                    import markdown
                    # Convert markdown to HTML
                    rendered_summary = markdown.markdown(str(summary_text))
                except ImportError:
                    # Fallback: simple regex for bold and newlines
                    safe_text = html.escape(str(summary_text))
                    # Bold: **text** -> <strong>text</strong>
                    rendered_summary = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', safe_text)
                    # Newlines
                    rendered_summary = rendered_summary.replace('\n', '<br>')
                
                blocks.append(f"""
                    <div class="teal-table-container mb-4">
                    <div class="table-header">
                        <h3 class="table-title">Prediction Summary</h3>
                        <span class="table-info">Analysis Results</span>
                    </div>
                    <div class="df-scroll-teal">
                        <div class="p-4">
                        <div class="prose text-gray-700">
                            {rendered_summary}
                        </div>
                        </div>
                    </div>
                    </div>
                    """)
            
            # Add baseline data if available
            if has_baseline_data:
                baseline_html = self.format_as_teal_table(baseline_df, "Baseline Energy Consumption")
                blocks.append(baseline_html)
            
            # Add modified data if available
            for i, mdf in enumerate(modified_dfs, start=1):
                if isinstance(mdf, pd.DataFrame) and not mdf.empty:
                    mod_html = self.format_as_teal_table(mdf, f"Retrofit scenario data #{i}")
                    blocks.append(mod_html)
            
            # Combine all blocks
            result_html = '<div class="space-y-4">' + ''.join(blocks) + '</div>'
            return result_html
            
        except Exception as e:
            print(f"🔮 HTML GENERATION ERROR: {e}")
            return f"<p>Error generating HTML from prediction data: {str(e)}</p>"

    def generate_table_from_raw_prediction(self, raw_result: dict) -> str:
        """Generate table format (no summary) from raw prediction result for format switching"""
        if not raw_result or not isinstance(raw_result, dict):
            return "No data available"
        
        try:
            # Extract data from raw result
            baseline_df = raw_result.get('baseline_df')
            modified_dfs = raw_result.get('modified_df_list', [])
            
            # Check if we have any real data
            has_baseline_data = isinstance(baseline_df, pd.DataFrame) and not baseline_df.empty
            has_modified_data = modified_dfs and any(isinstance(df, pd.DataFrame) and not df.empty for df in modified_dfs)
            
            if not has_baseline_data and not has_modified_data:
                return """
                    <div class="teal-table-container">
                        <div class="table-header">
                            <h3 class="table-title">Prediction Results</h3>
                            <span class="table-info">No data available</span>
                        </div>
                        <div class="df-scroll-teal">
                            <div class="p-4">
                                <p class="text-gray-600 mb-2">The prediction query did not generate any results.</p>
                            </div>
                        </div>
                    </div>
                    """
            
            # Build HTML tables with summary
            blocks = []
            
            # Extract summary
            summary_text = raw_result.get('summary', '') if isinstance(raw_result, dict) else ''
            
            # Summary block REMOVED as per user req
            # We only want the table here.

            
            # Helper to strict filter columns
            def filter_prediction_cols(df):
                if df is None or df.empty: return df
                
                # Columns to keep: IDs, Area, and Energy results
                keep_cols = []
                
                # 1. Identity columns
                id_cols = ['unit_id', 'building_id', 'OBJECTID', 'area', 'AREA']
                for col in df.columns:
                    if col in id_cols or col.lower() in ['unit_id', 'building_id', 'area']:
                        if col not in keep_cols:
                            keep_cols.append(col)
                
                # 2. Result columns
                for col in df.columns:
                    if col in keep_cols: continue
                    
                    col_lower = col.lower()
                    
                    # Check for year-based energy columns e.g. "2030_heat"
                    if re.match(r'^\d{4}_(heat|iod|cool|energy)', col_lower):
                        keep_cols.append(col)
                    # Check for other energy columns
                    elif '_heat' in col_lower or '_iod' in col_lower or '_cool' in col_lower:
                        keep_cols.append(col)
                    elif 'heating' in col_lower or 'cooling' in col_lower or 'energy' in col_lower:
                        keep_cols.append(col)
                
                # If we somehow found no specific columns, default to strict filtering (exclude features)
                if not keep_cols:
                     # Try to exclude known features at least
                     known_features = ['formfactor', 'widthtodepth', 'unitwwr', 'skyexposure', 'heatset', 'numberofpeople', 'lightdens', 'equipdens', 'uwall', 'uwindow', 'uroof', 'ugroundfloor', 'shgc', 'infiltration', 'boiler', 'vertical']
                     cols = [c for c in df.columns if not any(f in c.lower() for f in known_features)]
                     return df[cols]

                return df[keep_cols]

            # Add baseline table
            if has_baseline_data:
                filtered_baseline = filter_prediction_cols(baseline_df)
                baseline_html = self.format_as_teal_table(filtered_baseline, "Baseline Data")
                blocks.append(baseline_html)
            
            # Add modified tables
            if has_modified_data:
                for i, mod_df in enumerate(modified_dfs):
                    if isinstance(mod_df, pd.DataFrame) and not mod_df.empty:
                        filtered_mod = filter_prediction_cols(mod_df)
                        mod_html = self.format_as_teal_table(filtered_mod, f"Modified Scenario {i+1}")
                        blocks.append(mod_html)
            
            return '\n'.join(blocks) if blocks else "No table data available"
            
        except Exception as e:
            print(f"🔮 TABLE FORMAT GENERATION ERROR: {e}")
            return f"Error generating table format: {str(e)}"

    def format_analysis_for_display(self, analysis_results: Dict[str, Any]) -> str:
        """Format analysis results as professional HTML table"""
        if not analysis_results:
            return "No analysis results available"
        
        # Create professional styled HTML table
        html_parts = []
        html_parts.append('<div class="teal-table-container" style="margin: 20px 0; font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif;">')
        
        # Filter out OBJECTID correlations and get meaningful correlations
        meaningful_correlations = []
        
        if 'pearson' in analysis_results and 'significant_correlations' in analysis_results['pearson']:
            for corr in analysis_results['pearson']['significant_correlations']:
                if 'OBJECTID' not in corr['variable1'] and 'OBJECTID' not in corr['variable2']:
                    meaningful_correlations.append(('Pearson', corr, 'r'))
        
        if 'spearman' in analysis_results and 'significant_correlations' in analysis_results['spearman']:
            for corr in analysis_results['spearman']['significant_correlations']:
                if 'OBJECTID' not in corr['variable1'] and 'OBJECTID' not in corr['variable2']:
                    meaningful_correlations.append(('Spearman', corr, 'ρ'))
        
        if meaningful_correlations:
            html_parts.append('''
            <div style="background: linear-gradient(135deg, #0d9488 0%, #14b8a6 100%); 
                        color: white; padding: 20px; border-radius: 12px 12px 0 0; margin: 0;">
                <h3 style="margin: 0; font-size: 18px; font-weight: 600;">
                    Correlation
                </h3>
                <p style="margin: 8px 0 0 0; opacity: 0.9; font-size: 14px;">
                    Statistical relationships between building energy and properties
                </p>
            </div>
            ''')
            
            html_parts.append('''
            <table style="width: 100%; border-collapse: collapse; margin: 0; 
                          background: white; box-shadow: 0 4px 6px rgba(0,0,0,0.1);
                          border-radius: 0 0 12px 12px; overflow: hidden;">
                <thead>
                    <tr style="background: #f8fafc; border-bottom: 2px solid #e2e8f0;">
                        <th style="padding: 16px 20px; text-align: left; font-weight: 600; 
                                   color: #2d3748; border-right: 1px solid #e2e8f0;">Variables</th>
                        <th style="padding: 16px 20px; text-align: center; font-weight: 600; 
                                   color: #2d3748; border-right: 1px solid #e2e8f0;">Method</th>
                        <th style="padding: 16px 20px; text-align: center; font-weight: 600; 
                                   color: #2d3748; border-right: 1px solid #e2e8f0;">Correlation</th>
                        <th style="padding: 16px 20px; text-align: center; font-weight: 600; 
                                   color: #2d3748; border-right: 1px solid #e2e8f0;">Strength</th>
                        <th style="padding: 16px 20px; text-align: center; font-weight: 600; 
                                   color: #2d3748;">Interpretation</th>
                    </tr>
                </thead>
                <tbody>
            ''')
            
            for i, (method, corr, symbol) in enumerate(meaningful_correlations):
                # Determine row styling
                row_bg = "#ffffff" if i % 2 == 0 else "#f7fafc"
                
                # Enhanced strength indicators
                strength_indicators = {
                    "very_weak": ("Very Weak", "#9ca3af"),
                    "weak": ("Weak", "#fbbf24"), 
                    "moderate": ("Moderate", "#f97316"),
                    "strong": ("Strong", "#dc2626"),
                    "very_strong": ("Very Strong", "#1f2937")
                }
                
                strength_text, strength_color = strength_indicators.get(corr['strength'], ("Unknown", "#9ca3af"))
                direction_text = "(+)" if corr['direction'] == 'positive' else "(-)"
                direction_color = "#10b981" if corr['direction'] == 'positive' else "#ef4444"
                
                # Format variable names nicely
                var1 = corr['variable1'].replace('_', ' ').title().replace('heat', 'Heating').replace('uwall', 'Wall U-Value')
                var2 = corr['variable2'].replace('_', ' ').title().replace('heat', 'Heating').replace('uwall', 'Wall U-Value')
                
                html_parts.append(f'''
                    <tr style="background: {row_bg}; border-bottom: 1px solid #e2e8f0; 
                               transition: background-color 0.2s ease;"
                        onmouseover="this.style.background='#f1f5f9'" 
                        onmouseout="this.style.background='{row_bg}'">
                        <td style="padding: 16px 20px; border-right: 1px solid #e2e8f0;">
                            <div style="font-weight: 600; color: #1e293b; margin-bottom: 4px;">
                                {var1} ↔ {var2}
                            </div>
                            <div style="font-size: 12px; color: #64748b;">
                                {corr['sample_size']:,} buildings
                            </div>
                        </td>
                        <td style="padding: 16px 20px; text-align: center; border-right: 1px solid #e2e8f0;">
                            <span style="background: #e0f2fe; color: #0369a1; padding: 4px 8px; 
                                         border-radius: 6px; font-size: 12px; font-weight: 500;">
                                {method}
                            </span>
                        </td>
                        <td style="padding: 16px 20px; text-align: center; border-right: 1px solid #e2e8f0;">
                            <div style="font-weight: 700; font-size: 16px; color: #1e293b; margin-bottom: 2px;">
                                {symbol} = {corr['correlation']:.3f}
                            </div>
                            <div style="font-size: 11px; color: #64748b;">
                                p < 0.001 ***
                            </div>
                        </td>
                        <td style="padding: 16px 20px; text-align: center; border-right: 1px solid #e2e8f0;">
                            <div style="font-size: 12px; color: {strength_color}; font-weight: 600; margin-top: 2px;">
                                {strength_text}
                            </div>
                        </td>
                        <td style="padding: 16px 20px; text-align: center;">
                            <div style="color: {direction_color}; font-size: 14px; margin-bottom: 4px;">
                                {direction_text} {corr['direction'].title()}
                            </div>
                            <div style="font-size: 11px; color: #64748b; line-height: 1.4;">
                                {corr['interpretation']}
                            </div>
                        </td>
                    </tr>
                ''')
            
            html_parts.append('</tbody></table>')
            
            # Add professional summary
            if 'pearson' in analysis_results and 'summary' in analysis_results['pearson']:
                summary = analysis_results['pearson']['summary']
                meaningful_pairs = len(meaningful_correlations) // 2  # Divide by 2 since we show both Pearson and Spearman
                
                html_parts.append(f'''
                <div style="background: #f8fafc; padding: 20px; border-radius: 0 0 12px 12px; 
                           border-top: 1px solid #e2e8f0; margin-top: -1px;">
                    <div style="display: flex; justify-content: space-around; text-align: center;">
                        <div>
                            <div style="font-size: 24px; font-weight: 700; color: #1e293b;">
                                {meaningful_pairs}
                            </div>
                            <div style="font-size: 12px; color: #64748b; text-transform: uppercase; 
                                       letter-spacing: 0.5px;">Meaningful Correlations</div>
                        </div>
                        <div>
                            <div style="font-size: 24px; font-weight: 700; color: #1e293b;">
                                {corr['sample_size']:,}
                            </div>
                            <div style="font-size: 12px; color: #64748b; text-transform: uppercase; 
                                       letter-spacing: 0.5px;">Buildings Analyzed</div>
                        </div>
                        <div>
                            <div style="font-size: 24px; font-weight: 700; color: #1e293b;">
                                {summary['average_absolute_correlation']:.3f}
                            </div>
                            <div style="font-size: 12px; color: #64748b; text-transform: uppercase; 
                                       letter-spacing: 0.5px;">Avg. Correlation</div>
                        </div>
                    </div>
                </div>
                ''')
        else:
            html_parts.append('<p style="text-align: center; color: #64748b; padding: 40px;">No meaningful correlations found (excluding OBJECTID)</p>')
        
        html_parts.append('</div>')
        
        return "".join(html_parts)

    def is_empty_format(self, result_data: Dict[str, Any]) -> bool:
        """Check if result data has empty formats"""
        if not result_data:
            return True
        formats = result_data.get('formats', {})
        if not formats:
            return True
        return all(not v for v in formats.values())

    def format_explanation_html(self, explanation_text: str) -> str:
        """Format the explanation text as a teal table component"""
        try:
            # Escape HTML but preserve basic formatting if needed (though usually we want raw text rendered safely)
            # If explanation_text contains HTML, we might want to trust it or sanitize it. 
            # Assuming it's markdown-like or plain text from LLM.
            
            # Simple conversion of newlines to <br> for better readability if it's plain text
            formatted_text = explanation_text.replace('\n', '<br>')
            
            return f'''
            <div class="explanation-content" style="background: linear-gradient(135deg, #14b8a6, #0d9488); color: white; box-shadow: 0 4px 16px rgba(20, 184, 166, 0.2); border-radius: 16px; display: inline-block; max-width: calc(100% - 3.5rem); padding: 1.5rem; margin-left: 0; width: fit-content;">
                <div class="prose prose-invert max-w-none leading-relaxed text-lg">
                    {formatted_text}
                </div>
            </div>
            '''
        except Exception as e:
            return f'<div class="error">Error formatting explanation: {str(e)}</div>'

    def format_ranking_html(self, analysis_results: Dict[str, Any]) -> str:
        """Format ranking analysis results as HTML"""
        try:
            html_parts = []
            html_parts.append('''
            <div class="teal-table-container" style="margin: 20px 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
                <div style="background: linear-gradient(135deg, #0d9488 0%, #14b8a6 100%); 
                            color: white; padding: 20px; border-radius: 12px 12px 0 0; margin: 0;">
                    <h3 style="margin: 0; font-size: 18px; font-weight: 600;">
                        Building Rankings
                    </h3>
                    <p style="margin: 8px 0 0 0; opacity: 0.9; font-size: 14px;">
                        Top and bottom performers
                    </p>
                </div>
                <div class="df-scroll-teal" style="padding: 20px; background: #f8fafc;">
            ''')
            
            # Check for fresh analysis data first
            ranking_data = {}
            if 'tool_results' in analysis_results:
                ranking_data = analysis_results['tool_results'].get('fresh_analysis_data', {})
            elif 'ranking_results' in analysis_results:
                ranking_data = analysis_results
            elif 'results' in analysis_results and isinstance(analysis_results['results'], dict) and 'ranking_results' in analysis_results['results']:
                ranking_data = analysis_results['results']
            elif 'results' in analysis_results: # Direct results
                ranking_data = analysis_results
            
            # Smart agent message fallback
            if not ranking_data or ('ranking_results' not in ranking_data and 'ranked_buildings' not in ranking_data):
                messages_list = []
                if 'messages' in analysis_results and isinstance(analysis_results['messages'], list):
                    messages_list = analysis_results['messages']
                elif 'results' in analysis_results and isinstance(analysis_results['results'], dict) and 'messages' in analysis_results['results']:
                    messages_list = analysis_results['results']['messages']
                    
                if messages_list:
                    print("🔍 FORMATTER: Extracting ranking from smart agent messages...")
                    for msg in messages_list:
                        content = None
                        if hasattr(msg, 'content'):
                            content = msg.content
                        elif isinstance(msg, dict):
                             content = msg.get('content', '')
                        elif isinstance(msg, str):
                            content = msg
                        
                        if isinstance(content, str) and 'ranking_results' in content:
                            try:
                                import ast
                                import re
                                match = re.search(r'\{.*\}', content, re.DOTALL)
                                if match:
                                    parsed = ast.literal_eval(match.group(0))
                                    if 'ranking_results' in parsed:
                                        ranking_data = parsed['ranking_results']
                                        break
                            except: pass
                        elif isinstance(content, dict) and 'ranking_results' in content:
                             ranking_data = content['ranking_results']
                             break
            
            if ranking_data:
                # Display ranking parameters
                target_variable = ranking_data.get('target_variable', 'Unknown')
                order = ranking_data.get('order', 'Unknown')
                top_n = ranking_data.get('top_n', 'Unknown')
                
                readable_target = self.create_readable_variable_name(target_variable)
                
                html_parts.append(f'''
                <div style="background: white; padding: 16px; border-radius: 8px; border: 1px solid #e2e8f0; margin-bottom: 20px; display: flex; align-items: center; gap: 12px;">
                    <div style="background: #f0f9ff; color: #0369a1; width: 40px; height: 40px; border-radius: 8px; display: flex; align-items: center; justify-content: center; font-weight: bold;">
                        #{top_n}
                    </div>
                    <div>
                        <div style="font-size: 12px; color: #64748b; font-weight: 600; text-transform: uppercase;">Criteria</div>
                        <div style="font-size: 14px; color: #1e293b; font-weight: 500;">
                            {order.title()} by {readable_target}
                        </div>
                    </div>
                </div>
                ''')
                
                # Display results table
                results = ranking_data.get('results', [])
                
                # Helper to render table
                def render_ranking_table(items):
                    table_html = '''
                    <table style="width: 100%; border-collapse: collapse; background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.1);">
                        <thead>
                            <tr style="background: #f1f5f9; border-bottom: 2px solid #e2e8f0;">
                                <th style="padding: 12px 16px; text-align: left; width: 60px; font-weight: 600; color: #475569;">Rank</th>
                                <th style="padding: 12px 16px; text-align: left; font-weight: 600; color: #475569;">Building / Unit ID</th>
                                <th style="padding: 12px 16px; text-align: right; font-weight: 600; color: #475569;">Value</th>
                            </tr>
                        </thead>
                        <tbody>
                    '''
                    for i, item in enumerate(items, 1):
                        unit_id = item.get('unit_id') or item.get('building_id') or 'Unknown'
                        value = item.get('value', 0)
                        row_bg = "#ffffff" if i % 2 == 0 else "#f8fafc"
                        
                        # Highlight top 3
                        rank_badge = f'<span style="color: #64748b; font-weight: 500;">{i}</span>'
                        if i == 1: rank_badge = '<span style="background: #fef3c7; color: #d97706; padding: 2px 8px; border-radius: 12px; font-size: 12px; font-weight: 700;">1st</span>'
                        elif i == 2: rank_badge = '<span style="background: #f1f5f9; color: #64748b; padding: 2px 8px; border-radius: 12px; font-size: 12px; font-weight: 700;">2nd</span>'
                        elif i == 3: rank_badge = '<span style="background: #ffedd5; color: #c2410c; padding: 2px 8px; border-radius: 12px; font-size: 12px; font-weight: 700;">3rd</span>'
                        
                        table_html += f'''
                        <tr style="background: {row_bg}; border-bottom: 1px solid #f1f5f9;">
                            <td style="padding: 12px 16px;">{rank_badge}</td>
                            <td style="padding: 12px 16px; font-family: monospace; color: #334155;">{unit_id}</td>
                            <td style="padding: 12px 16px; text-align: right; font-weight: 600; color: #0f172a;">{value:.2f}</td>
                        </tr>
                        '''
                    table_html += '</tbody></table>'
                    return table_html

                if results and isinstance(results, list):
                    html_parts.append(render_ranking_table(results))
                    
                elif results and isinstance(results, dict):
                    # Grouped results (e.g. by scenario)
                    for scenario, data in results.items():
                        html_parts.append(f'''
                        <div style="margin-bottom: 24px;">
                            <h4 style="margin: 0 0 12px 0; font-size: 16px; font-weight: 600; color: #334155;">{scenario.title()} Scenario</h4>
                            {render_ranking_table(data) if data else '<p style="color: #64748b; font-style: italic;">No data.</p>'}
                        </div>
                        ''')
                else:
                    html_parts.append('<div style="text-align: center; padding: 40px; color: #64748b;">No ranking results available.</div>')
            else:
                html_parts.append('<div style="text-align: center; padding: 40px; color: #64748b;">No ranking data found.</div>')
            
            html_parts.append('</div></div>')
            return ''.join(html_parts)
            
        except Exception as e:
            return f'<div class="teal-table-container"><div class="table-header"><h3 class="table-title">Ranking Format Error</h3></div><div class="df-scroll-teal"><p class="p-4 text-red-600">Error formatting ranking results: {str(e)}</p></div></div>'




    def format_prediction_summary_html(self, summary_text: str) -> str:
        """Format simple prediction summary text as a teal component"""
        try:
            # Parse markdown if available to handle **bold**, etc.
            try:
                import markdown
                rendered_text = markdown.markdown(summary_text)
            except ImportError:
                import html
                import re
                # Fallback basic parsing
                safe_text = html.escape(summary_text)
                rendered_text = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', safe_text)
                rendered_text = rendered_text.replace('\n', '<br>')

            return f'''
            <div class="teal-table-container" style="margin-bottom: 20px;">
                <div class="table-header">
                    <h3 class="table-title">📊 Prediction Status</h3>
                </div>
                <div class="df-scroll-teal" style="padding: 20px;">
                    <div class="prose prose-sm text-gray-700 leading-relaxed">
                        {rendered_text}
                    </div>
                </div>
            </div>
            '''
        except Exception as e:
             return f'<div class="error">Error formatting summary: {str(e)}</div>'
