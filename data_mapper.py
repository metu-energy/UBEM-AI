import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Union
import logging
from dataclasses import dataclass, field
import json

@dataclass
class ToolResult:
    tool_name: str
    data: Any
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = 0.0

class DataMapper:
    """
    Central component for standardizing data passing between tools.
    Handles conversion between Prediction, Analysis, and Visualization formats.
    """
    
    def __init__(self):
        self.results_history: List[ToolResult] = []
        self.logger = logging.getLogger(__name__)
        # Add data_store for compatibility if needed, or just use results_history
        self.data_store = {} 

    def register_tool_output(self, tool_name: str, output: Any, metadata: Dict[str, Any] = None):
        """Register output from a tool execution"""
        import time
        if metadata is None:
            metadata = {}
            
        result = ToolResult(
            tool_name=tool_name,
            data=output,
            metadata=metadata,
            timestamp=time.time()
        )
        self.results_history.append(result)
        
        # Store in data_store for key-based access if needed (legacy compatibility)
        key = f"{tool_name}_result_{len(self.results_history)}"
        self.data_store[key] = output
        
        self.logger.info(f"DATA MAPPER: Registered output from {tool_name}")

    def get_data_for_analysis(self, query_context: str = "") -> Optional[pd.DataFrame]:
        """
        Retrieve and format data for analysis (e.g., correlation, summary stats).
        Prioritizes recent prediction results and handles multi-scenario merging.
        NOW ACCUMULATES ALL PREDICTION RESULTS FROM SESSION HISTORY.
        """
        # 1. Collect ALL prediction results from history, not just the latest
        prediction_results = []
        for result in self.results_history:
            if "predict" in result.tool_name:
                prediction_results.append(result)
        
        # 2. Get latest filter result
        latest_filter = self._get_latest_result("filter")
        
        # 3. Determine priority based on recency - CRITICAL FIX
        # Check if filter result is newer than the last prediction
        latest_prediction = prediction_results[-1] if prediction_results else None
        
        filter_time = latest_filter.timestamp if latest_filter else 0
        predict_time = latest_prediction.timestamp if latest_prediction else 0
        
        # If filter is newer than prediction (or no predictions exist), use filter data
        if latest_filter and filter_time > predict_time:
            self.logger.info(f"DATA MAPPER: Filter result (t={filter_time}) is newer than prediction (t={predict_time}). Using filter data.")
            if isinstance(latest_filter.data, pd.DataFrame):
                return latest_filter.data

        # 4. If we have predictions and they are newer (or no filter), use them
        if prediction_results:
            self.logger.info(f"DATA MAPPER: Found {len(prediction_results)} prediction results to merge for analysis")
            
            # Format and merge all prediction results
            merged_df = pd.DataFrame()
            dfs_to_merge = []
            
            for i, pred_result in enumerate(prediction_results):
                # Format individual result
                df = self._format_prediction_for_analysis(pred_result.data)
                if not df.empty:
                    # Optional: Add a tracking ID or ensure scenario uniqueness if needed
                    # But _format_prediction_for_analysis handles scenarios internally (Baseline, Modified 1...)
                    # If we blindly concat, we might have multiple "Baseline" rows for different buildings, which is GOOD.
                    # But if we have multiple "Baseline" rows for the SAME building from different runs, that's ambiguous.
                    # For now, we assume the user is building up a dataset (e.g. Group A then Group B).
                    dfs_to_merge.append(df)
            
            if dfs_to_merge:
                merged_df = pd.concat(dfs_to_merge, ignore_index=True)
                # Drop duplicates - consider filter_group if present
                dedup_cols = ['unit_id', 'scenario']
                if 'filter_group' in merged_df.columns:
                    dedup_cols.append('filter_group')
                merged_df = merged_df.drop_duplicates(subset=dedup_cols, keep='last')
                return merged_df

        # Fallback to filter data if no predictions (and we didn't return it above)
        if latest_filter and isinstance(latest_filter.data, pd.DataFrame):
             return latest_filter.data
                 
        return None

    def get_data_for_visualization(self, query_context: str = "") -> Dict[str, Any]:
        """
        Retrieve and format data for visualization.
        Returns a dictionary with 'sql_data' (DataFrame) and optional metadata.
        """
        # 1. Check if user wants to visualize analysis results
        # Check the most recent tool output to infer context
        last_tool = self.results_history[-1] if self.results_history else None
        last_was_analysis = last_tool and "analyze" in last_tool.tool_name
        
        # Keywords that strongly suggest analysis visualization
        analysis_keywords = ["analy", "correlation", "trend", "change", "stat"]
        explicit_analysis_request = query_context and any(k in query_context.lower() for k in analysis_keywords)
        
        # Contextual reference keywords ("these", "it", "results")
        context_keywords = ["these", "those", "it", "result", "data", "plot", "graph", "chart"]
        is_contextual = query_context and any(k in query_context.lower() for k in context_keywords)

        # 1. Try to get analysis data if explicitly requested OR if it was the last action and user is referring to context
        if explicit_analysis_request or (last_was_analysis and is_contextual):
            latest_analysis = self._get_latest_result("analyze")
            
            # CRITICAL FIX: Check if we have a fresher filter result that supersedes this analysis
            # If user ran Filter -> Visualize, they likely want to visualize the NEW data, not old analysis
            latest_filter = self._get_latest_result("filter")
            is_analysis_stale = False
            
            if latest_analysis and latest_filter:
                if latest_filter.timestamp > latest_analysis.timestamp:
                    self.logger.info(f"DATA MAPPER: Found fresh filter data (t={latest_filter.timestamp}) newer than analysis (t={latest_analysis.timestamp}). Ignoring stale analysis.")
                    is_analysis_stale = True
            
            if latest_analysis and not is_analysis_stale:
                viz_result = self.convert_analysis_to_viz(latest_analysis.data)
                if "error" not in viz_result:
                    return viz_result

        # 2. Default to prediction/filtration data
        latest_prediction = self._get_latest_result("predict")
        if latest_prediction:
            df = self._format_prediction_for_visualization(latest_prediction.data)
            return {"sql_data": df}
            
        latest_filter = self._get_latest_result("filter")
        if latest_filter and isinstance(latest_filter.data, pd.DataFrame):
            # Add scenario column for consistency
            df = latest_filter.data.copy()
            if 'scenario' not in df.columns:
                df['scenario'] = 'Baseline'
            return {"sql_data": df}

        return {"error": "No suitable data found for visualization"}

    def convert_analysis_to_viz(self, analysis_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert analysis results (dict) into visualization-ready format (DataFrame).
        """
        try:
            # Handle Multi-Scenario Correlation Analysis (NEW FORMAT)
            if analysis_result.get('multi_scenario') and 'correlations_by_scenario' in analysis_result:
                correlations_by_scenario = analysis_result['correlations_by_scenario']
                scenarios = analysis_result.get('scenarios_analyzed', [])
                
                viz_data = []
                
                # Extract correlation matrices for each scenario
                for scenario in scenarios:
                    if scenario not in correlations_by_scenario:
                        continue
                    
                    scenario_corrs = correlations_by_scenario[scenario]
                    
                    # Process each method (pearson, spearman)
                    for method, method_data in scenario_corrs.items():
                        if not isinstance(method_data, dict):
                            continue
                        
                        # Get the correlation matrix
                        matrix = method_data.get('matrix', {})
                        
                        # Convert matrix to long format for visualization
                        for var1, correlations in matrix.items():
                            for var2, corr_value in correlations.items():
                                # Skip self-correlations and NaN values
                                if var1 == var2 or pd.isna(corr_value):
                                    continue
                                
                                # Get significance from significant_pairs if available
                                sig_pairs = method_data.get('significant_pairs', [])
                                significance = 'not_significant'
                                p_value = None
                                
                                for pair in sig_pairs:
                                    if ((pair['variable1'] == var1 and pair['variable2'] == var2) or
                                        (pair['variable1'] == var2 and pair['variable2'] == var1)):
                                        significance = pair.get('significance', 'unknown')
                                        p_value = pair.get('p_value')
                                        break
                                
                                viz_data.append({
                                    'Scenario': scenario,
                                    'Variable1': var1,
                                    'Variable2': var2,
                                    'Correlation': corr_value,
                                    'Method': method.capitalize(),
                                    'Significance': significance,
                                    'P_Value': p_value
                                })
                
                if viz_data:
                    df = pd.DataFrame(viz_data)
                    self.logger.info(f"DATA MAPPER: Converted multi-scenario correlation to viz format, shape: {df.shape}")
                    return {
                        "sql_data": df, 
                        "viz_type": "correlation_heatmap",
                        "is_correlation_matrix": True,
                        "scenarios": scenarios
                    }
            
            # Handle Single-Scenario Correlation Analysis (LEGACY FORMAT)
            if 'correlations' in analysis_result:
                correlations = analysis_result['correlations']
                # Get scenarios if available
                scenarios_analyzed = analysis_result.get('scenarios_analyzed', ['Current Data'])
                
                # Determine scenario label
                if len(scenarios_analyzed) > 1:
                    scenario_label = 'All Scenarios Combined'
                else:
                    scenario_label = scenarios_analyzed[0] if scenarios_analyzed else 'Current Data'
                
                # Flatten correlation data for visualization
                viz_data = []
                
                # Check structure - could be {method: {matrix: ...}} or direct
                for method, data in correlations.items():
                    if isinstance(data, dict) and 'matrix' in data:
                        # Extract from matrix
                        matrix = data['matrix']
                        for var1, correlations_dict in matrix.items():
                            for var2, corr_value in correlations_dict.items():
                                # Skip self-correlations and NaN
                                if var1 == var2 or pd.isna(corr_value):
                                    continue
                                
                                # Get significance from significant_pairs
                                sig_pairs = data.get('significant_pairs', [])
                                significance = 'not_significant'
                                p_value = None
                                
                                for pair in sig_pairs:
                                    if ((pair['variable1'] == var1 and pair['variable2'] == var2) or
                                        (pair['variable1'] == var2 and pair['variable2'] == var1)):
                                        significance = pair.get('significance', 'unknown')
                                        p_value = pair.get('p_value')
                                        break
                                
                                viz_data.append({
                                    'Scenario': scenario_label,
                                    'Variable1': var1,
                                    'Variable2': var2,
                                    'Correlation': corr_value,
                                    'Method': method.capitalize(),
                                    'Significance': significance,
                                    'P_Value': p_value
                                })
                
                if viz_data:
                    df = pd.DataFrame(viz_data)
                    self.logger.info(f"DATA MAPPER: Converted single-scenario correlation to viz format, shape: {df.shape}")
                    return {
                        "sql_data": df, 
                        "viz_type": "correlation_heatmap",
                        "is_correlation_matrix": True,
                        "scenarios": scenarios_analyzed
                    }

            # Handle Summary Statistics
            if 'summary_statistics' in analysis_result:
                stats = analysis_result['summary_statistics']
                viz_data = []
                
                # Handle scenario comparison format
                if 'comparison' in analysis_result:
                     comparison = analysis_result['comparison']
                     for var, metrics in comparison.items():
                         viz_data.append({
                             'Variable': var,
                             'Baseline Mean': metrics.get('baseline_mean'),
                             'Modified Mean': metrics.get('modified_mean'),
                             'Percent Change': metrics.get('percent_change')
                         })
                # Handle standard format
                else:
                    for var, metrics in stats.items():
                        if isinstance(metrics, dict):
                            row = {'Variable': var}
                            row.update(metrics)
                            viz_data.append(row)
                            
                if viz_data:
                    return {"sql_data": pd.DataFrame(viz_data), "viz_type": "bar"}

            # Handle Outlier Detection
            if 'outliers_detected' in analysis_result:
                outliers = analysis_result['outliers_detected']
                viz_data = []
                
                for col, details in outliers.items():
                    # Flatten detailed outlier info
                    if 'details' in details:
                        for item in details:
                            row = {'Variable': col, 'Value': item.get('value')}
                            # Add ID columns if available
                            for id_col in ['unit_id', 'building_id', 'OBJECTID']:
                                if id_col in item:
                                    row[id_col] = item[id_col]
                            viz_data.append(row)
                    # Fallback if no details
                    elif 'min_outlier' in details:
                         viz_data.append({
                             'Variable': col,
                             'Min Outlier': details.get('min_outlier'),
                             'Max Outlier': details.get('max_outlier'),
                             'Count': details.get('count')
                         })

                if viz_data:
                    return {"sql_data": pd.DataFrame(viz_data), "viz_type": "scatter"}

            # Handle Energy Savings
            if 'yearly_savings' in analysis_result:
                savings = analysis_result['yearly_savings']
                viz_data = []
                
                for year, metrics in savings.items():
                    viz_data.append({
                        'Year': int(year),
                        'Baseline Mean': metrics.get('baseline_mean'),
                        'Modified Mean': metrics.get('modified_mean'),
                        'Reduction (%)': metrics.get('reduction_percentage'),
                        'Absolute Reduction': metrics.get('absolute_reduction')
                    })
                    
                if viz_data:
                    return {"sql_data": pd.DataFrame(viz_data), "viz_type": "bar"}

            # Handle Ranking
            if 'ranking_type' in analysis_result and 'results' in analysis_result:
                ranking_results = analysis_result['results']
                if ranking_results:
                    return {"sql_data": pd.DataFrame(ranking_results), "viz_type": "bar"}

            # Handle Yearly Rate of Change / Yearly Means
            if analysis_result.get('analysis_type') == 'yearly_rate_of_change' or 'scenarios' in analysis_result:
                scenarios = analysis_result.get('scenarios', {})
                viz_data = []
                
                for scenario_name, scenario_data in scenarios.items():
                    # Handle yearly means
                    if 'yearly_means' in scenario_data:
                        means = scenario_data['yearly_means']
                        for year, value in means.items():
                            viz_data.append({
                                'year': int(year),
                                'value': value,
                                'scenario': scenario_name,
                                'metric': analysis_result.get('variable_pattern', 'value')
                            })
                            
                if viz_data:
                    return {"sql_data": pd.DataFrame(viz_data), "viz_type": "line"}

            return {"error": "Could not convert analysis result to visualization format"}
            
        except Exception as e:
            self.logger.error(f"Error converting analysis to viz: {e}")
            return {"error": str(e)}

    def _get_latest_result(self, tool_name_fragment: str) -> Optional[ToolResult]:
        """Get the most recent result from a tool matching the fragment"""
        for result in reversed(self.results_history):
            if tool_name_fragment in result.tool_name:
                return result
        return None

    def _format_prediction_for_analysis(self, prediction_data: Any) -> pd.DataFrame:
        """
        Flatten prediction results (baseline + modifications) into a single DataFrame
        ready for analysis (with 'scenario' column).
        """
        # Handle raw dictionary from tool output
        if isinstance(prediction_data, dict):
            # Check for 'raw_result' wrapper
            if 'raw_result' in prediction_data:
                prediction_data = prediction_data['raw_result']
            
            # Extract filter_group from metadata
            filter_group = prediction_data.get('metadata', {}).get('filter_group', 'All Buildings')
            self.logger.info(f"DATA MAPPER: Extracting filter_group: '{filter_group}'")
            
            # Extract from full state if available (more robust)
            if 'full_prediction_state' in prediction_data:
                state = prediction_data['full_prediction_state']
                dfs = []
                
                # 1. Baseline
                if state.get('filtered_baseline_df') is not None and not state['filtered_baseline_df'].empty:
                    df = state['filtered_baseline_df'].copy()
                    # Ensure unit_id is a column
                    if 'unit_id' not in df.columns:
                        try:
                            df = df.reset_index()
                            # If reset_index created 'index' column and still no 'unit_id', rename it
                            if 'unit_id' not in df.columns and 'index' in df.columns:
                                df = df.rename(columns={'index': 'unit_id'})
                            elif 'unit_id' not in df.columns and len(df.columns) > 0:
                                # Fallback: rename first column to unit_id
                                old_cols = list(df.columns)
                                new_cols = ['unit_id'] + old_cols[1:]
                                df.columns = new_cols
                        except Exception as e:
                            print(f"⚠️ DATA MAPPER: Error processing baseline index: {e}")
                            # Skip this baseline if we can't process it
                            df = None
                    
                    if df is not None:
                        df['scenario'] = 'Baseline'
                        df['filter_group'] = filter_group  # Add filter_group column
                        dfs.append(df)
                
                # 2. Modifications - Merge Inputs + Outputs
                # CRITICAL FIX: Prioritize filtered_modified_df if available (contains post-filtered results)
                if state.get('filtered_modified_df') and isinstance(state['filtered_modified_df'], list):
                    for i, mod_df in enumerate(state['filtered_modified_df']):
                        if mod_df is not None and not mod_df.empty:
                            df = mod_df.copy()
                            # Ensure unit_id is a column
                            if 'unit_id' not in df.columns:
                                try:
                                    df = df.reset_index()
                                    # If reset_index created 'index' column and still no 'unit_id', rename it
                                    if 'unit_id' not in df.columns and 'index' in df.columns:
                                        df = df.rename(columns={'index': 'unit_id'})
                                    elif 'unit_id' not in df.columns and len(df.columns) > 0:
                                        # Fallback: rename first column to unit_id
                                        old_cols = list(df.columns)
                                        new_cols = ['unit_id'] + old_cols[1:]
                                        df.columns = new_cols
                                except Exception as e:
                                    print(f"⚠️ DATA MAPPER: Error processing modified index: {e}")
                                    continue
                            df['scenario'] = f'Modified {i+1}'
                            df['filter_group'] = filter_group  # Add filter_group column
                            dfs.append(df)
                            
                # Fallback to reconstructing from modification_results if filtered list is empty/missing
                elif state.get('modification_results'):
                    for i, mod in enumerate(state['modification_results']):
                        # Get prediction results (outputs)
                        preds = mod.prediction if hasattr(mod, 'prediction') else mod.get('prediction')
                        if not preds: continue
                        
                        # Construct output DF
                        df_out = pd.DataFrame()
                        
                        # Handle both object and dict
                        if isinstance(preds, dict):
                            heating_df = preds.get('heating_df', pd.DataFrame())
                            iod_df = preds.get('iod_df', pd.DataFrame())
                        else:
                            heating_df = getattr(preds, 'heating_df', pd.DataFrame())
                            iod_df = getattr(preds, 'iod_df', pd.DataFrame())

                        # Ensure unit_id is a column in source DFs
                        if not heating_df.empty and 'unit_id' not in heating_df.columns:
                            heating_df = heating_df.reset_index()
                            # If index wasn't named 'unit_id', rename the resulting index column
                            if 'unit_id' not in heating_df.columns and 'index' in heating_df.columns:
                                heating_df = heating_df.rename(columns={'index': 'unit_id'})
                            elif 'unit_id' not in heating_df.columns:
                                # Fallback: assume first column is unit_id after reset
                                old_cols = list(heating_df.columns)
                                new_cols = ['unit_id'] + old_cols[1:] if len(old_cols) > 0 else ['unit_id']
                                heating_df.columns = new_cols

                        if not iod_df.empty and 'unit_id' not in iod_df.columns:
                            iod_df = iod_df.reset_index()
                            # If index wasn't named 'unit_id', rename the resulting index column
                            if 'unit_id' not in iod_df.columns and 'index' in iod_df.columns:
                                iod_df = iod_df.rename(columns={'index': 'unit_id'})
                            elif 'unit_id' not in iod_df.columns:
                                # Fallback: assume first column is unit_id after reset
                                old_cols = list(iod_df.columns)
                                new_cols = ['unit_id'] + old_cols[1:] if len(old_cols) > 0 else ['unit_id']
                                iod_df.columns = new_cols

                        if not heating_df.empty and not iod_df.empty:
                            df_out = heating_df.merge(iod_df, on=["unit_id", "building_id", "area"], how="outer")
                        elif not heating_df.empty:
                            df_out = heating_df
                        elif not iod_df.empty:
                            df_out = iod_df
                            
                        if df_out.empty: continue

                        # Get input features (inputs)
                        mod_df_input = mod.modified_df if hasattr(mod, 'modified_df') else mod.get('modified_df')
                        
                        # Merge Inputs into Outputs
                        if isinstance(mod_df_input, pd.DataFrame) and not mod_df_input.empty:
                            # Define features to keep
                            feature_cols = ['formFactor', 'widthToDepth', 'unitwwrNorth', 'unitwwrWest', 'unitwwrSouth', 'unitwwrEast',
                                            'skyExposureNorth', 'skyExposureWest', 'skyExposureSouth', 'skyExposureEast', 'HeatSet',
                                            'NumberOfPeople', 'LightDens', 'equipDens', 'uWall', 'uWindow', 'uRoof', 'uGroundFloor',
                                            'SHGCWindow', 'Infiltration', 'boilerEfficiency', 'verticalBoundary']
                            
                            available_feats = [c for c in feature_cols if c in mod_df_input.columns]
                            
                            if available_feats:
                                # Check if output is building-level (no unit_id)
                                if 'unit_id' not in df_out.columns and 'building_id' in df_out.columns:
                                    # Aggregate input features to building level
                                    # U-values -> MAX, Others -> MEAN
                                    agg_dict = {}
                                    for feat in available_feats:
                                        if feat in ['uWall', 'uWindow', 'uRoof', 'uGroundFloor']:
                                            agg_dict[feat] = 'max'
                                        else:
                                            agg_dict[feat] = 'mean'
                                    
                                    # Group by building_id
                                    if 'building_id' in mod_df_input.columns:
                                        feats_df = mod_df_input.groupby('building_id')[available_feats].agg(agg_dict).reset_index()
                                        df_out = df_out.merge(feats_df, on='building_id', how='left', suffixes=('', '_input'))
                                
                                else:
                                    # Standard unit-level merge
                                    cols_to_select = ['unit_id'] + [c for c in available_feats if c != 'unit_id']
                                    if 'unit_id' in mod_df_input.columns:
                                        feats_df = mod_df_input[cols_to_select].copy()
                                        df_out = df_out.merge(feats_df, on='unit_id', how='left', suffixes=('', '_input'))
                        
                        df_out['scenario'] = f'Modified {i+1}'
                        df_out['filter_group'] = filter_group  # Add filter_group column
                        dfs.append(df_out)
                
                if dfs:
                    return pd.concat(dfs, ignore_index=True)

            # Fallback to pre-processed lists if state not available
            dfs = []
            if 'baseline_df' in prediction_data and prediction_data['baseline_df'] is not None:
                df = prediction_data['baseline_df'].copy()
                df['scenario'] = 'Baseline'
                dfs.append(df)
            
            if 'modified_df_list' in prediction_data:
                for i, mod_df in enumerate(prediction_data['modified_df_list']):
                    if mod_df is not None:
                        df = mod_df.copy()
                        df['scenario'] = f'Modified {i+1}'
                        dfs.append(df)
            
            if dfs:
                return pd.concat(dfs, ignore_index=True)
        
        return pd.DataFrame()

    def _format_prediction_for_visualization(self, prediction_data: Any) -> pd.DataFrame:
        """
        Format prediction results for visualization. 
        Similar to analysis format but might preserve more metadata or structure if needed.
        """
        # For now, the analysis format (long form with scenario column) is also perfect for visualization
        return self._format_prediction_for_analysis(prediction_data)

    def get_data(self, key: str, tool_type: str = None) -> Optional[Any]:
        """Legacy compatibility method"""
        if key in self.data_store:
            return self.data_store[key]
        return None