# data_analysis_tool.py - Advanced Statistical Analysis Agent
import logging
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Any, Optional, Union, Tuple
from scipy import stats
from scipy.stats import pearsonr, spearmanr, kendalltau
from dataclasses import dataclass
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field
import json
import re

from prompts.prompt_manager import PromptManager

# Statistical tool schemas for LLM binding
class SummaryStatsInput(BaseModel):
    query: str = Field(description="Description of what statistics are needed")
    data_key: Optional[str] = Field(default=None, description="Specific data source (optional)")
    target_variables: Optional[List[str]] = Field(default=None, description="List of specific variables to analyze (e.g., ['boilerEfficiency', 'uWall'])")
    specific_scenarios: Optional[List[str]] = Field(default=None, description="List of scenarios to include (e.g., ['Baseline', 'Modified'])")
    filter_query: Optional[str] = Field(default=None, description="Pandas query string to filter data before analysis (e.g. 'uWindow < 1.5')")

class CorrelationInput(BaseModel):
    query: str = Field(description="Description of correlation analysis needed")
    data_key: Optional[str] = Field(default=None, description="Specific data source (optional)")
    target_variables: Optional[List[str]] = Field(default=None, description="List of specific variables to correlate")
    method: str = Field(default="pearson", description="Correlation method: pearson, spearman, or both")
    specific_scenarios: Optional[List[str]] = Field(default=None, description="List of scenarios to analyze separately")

class ColumnFinderInput(BaseModel):
    pattern: str = Field(description="Pattern to search for in column names (e.g., 'iod', 'heat', 'cool')")
    data_info: str = Field(description="Description of available data to search through")

class RankBuildingsInput(BaseModel):
    target_variable: str = Field(description="Column to rank by (e.g., '2080_iod', '2050_heat')")
    order: str = Field(default="ascending", description="Sort order: 'ascending' (lowest first) or 'descending' (highest first)")
    top_n: int = Field(default=10, description="Number of top results to return")
    specific_scenarios: Optional[List[str]] = Field(default=None, description="List of scenarios to include (e.g., ['Modified'])")

class OutlierDetectionInput(BaseModel):
    target_variables: Optional[List[str]] = Field(default=None, description="List of variables to check for outliers")
    method: str = Field(default='iqr', description="Method to use ('iqr' or 'zscore')")

class EnergySavingsInput(BaseModel):
    variable_pattern: str = Field(default="Qheating", description="Pattern to match variable (e.g., 'Qheating', 'iod')")
    start_year: Optional[int] = Field(default=None, description="Start year for analysis")
    end_year: Optional[int] = Field(default=None, description="End year for analysis")

class YearlyChangeInput(BaseModel):
    variable_pattern: str = Field(default="Qheating", description="Pattern to match variable (e.g., 'Qheating')")
    start_year: Optional[int] = Field(default=None, description="Start year for analysis")
    end_year: Optional[int] = Field(default=None, description="End year for analysis")





class DataAnalysisTool:
    """
    Advanced statistical analysis tool with AI reasoning capabilities
    """
    
    # Class Constants
    CACHE_KEY_PATTERNS = {
        'heating': ['qheat', 'heating', 'thermal_energy'],
        'cooling': ['qcool', 'cooling'],
        'energy': ['iod', 'energy', 'consumption'], 
        'building_features': ['area', 'volume', 'age', 'occupancy'],
        'location': ['district', 'block', 'zone']
    }

    MLP_INPUT_FEATURES = [
        'formFactor', 'widthToDepth', 'unitwwrNorth', 'unitwwrWest', 'unitwwrSouth', 'unitwwrEast',
        'skyExposureNorth', 'skyExposureWest', 'skyExposureSouth', 'skyExposureEast', 'HeatSet',
        'NumberOfPeople', 'LightDens', 'equipDens', 'uWall', 'uWindow', 'uRoof', 'uGroundFloor', 
        'SHGCWindow', 'Infiltration', 'boilerEfficiency', 'verticalBoundary'
    ]

    VARIABLE_MAPPING = {
        'Theating': 'HeatSet',
        'theating': 'HeatSet', 
        'heatset': 'HeatSet',
        'heating setpoint': 'HeatSet',
        'Qheating': 'heating_energy',  # Special marker for heating energy columns
        'qheating': 'heating_energy',
        'thermal energy': 'heating_energy',
        'heating energy': 'heating_energy'
    }

    ALTERNATIVE_COLUMN_NAMES = {
        'uWall': ['u_wall', 'U_wall', 'Uwall'],
        'uWindow': ['u_window', 'U_window', 'Uwindow'],
        'uRoof': ['u_roof', 'U_roof', 'Uroof'],
        'uGroundFloor': ['u_ground_floor', 'U_ground_floor', 'Ugroundfloor'],
        'SHGCWindow': ['shgc', 'SHGC', 'shgc_window'],
        'HeatSet': ['heating_setpoint', 'heat_setpoint', 'Theating'],
        'NumberOfPeople': ['occupancy', 'people', 'PPL'],
        'LightDens': ['lighting_density', 'LPD'],
        'equipDens': ['equipment_density'],
        'boilerEfficiency': ['boiler_efficiency', 'nboiler']
    }

    SMART_AGENT_SYSTEM_PROMPT = PromptManager.DATA_ANALYSIS_TOOL_PROMPT

    def __init__(self, llm: BaseChatModel, orchestrator=None):
        self.llm = llm
        self.orchestrator = orchestrator
        self.current_data = None  # Store current data for bound tools
        
        # Use class constant for cache patterns
        self.cache_key_patterns = self.CACHE_KEY_PATTERNS
        
        # Add bound statistical tools that LLM can call
        self.bound_tools = [
            self._create_summary_stats_tool(),
            self._create_correlation_tool(),
            self._create_outlier_detection_tool(),
            self._create_energy_savings_tool(),
            self._create_yearly_change_tool(),
            self._create_ranking_tool()
        ]
        
    def analyze_data(self, user_query: str, data: pd.DataFrame = None) -> Dict[str, Any]:
        """
        Main entry point for statistical analysis with LLM-driven column selection
        
        Args:
            user_query: Natural language query about statistical analysis
            data: Optional dataframe, will try to get from cache if None
            
        Returns:
            Analysis results with statistics, correlations, and visualizations
        """
        try:
            # Get data if not provided - prioritize cached prediction/analysis data via DataMapper
            if data is None:
                if self.orchestrator and hasattr(self.orchestrator, 'data_mapper'):
                    data = self.orchestrator.data_mapper.get_data_for_analysis(user_query)
                else:
                    # Fallback if no orchestrator/mapper
                    data = self._get_suitable_data(self._parse_analysis_request(user_query))
                
            if data is None or data.empty:
                return {
                    "success": False,
                    "error": "No suitable data found for analysis",
                    "suggestion": "Try running a filter or prediction query first"
                }
            
            print(f"🔧 DATA ANALYSIS DEBUG: Using data with shape {data.shape}")
            print(f"🔧 DATA ANALYSIS DEBUG: Available columns: {list(data.columns)[:10]}...")
            
            # Store data for bound tools
            self.current_data = data
            
            # Use LLM with bound statistical tools to analyze data intelligently
            results = self.smart_analysis_agent(user_query, data=data)
            
            # Cache the results
            self._cache_analysis_results(results, user_query)
            
            return {
                "success": True,
                "analysis_type": results.get('analysis_type', 'smart_agent_analysis'),
                "results": results,
                "data_shape": data.shape,
                "columns_analyzed": results.get('columns_analyzed', [])
            }
            
        except Exception as e:
            logging.error(f"DATA ANALYSIS ERROR: {e}")
            return {
                "success": False,
                "error": str(e),
                "suggestion": "Please check your query or data format"
            }
    
    def _parse_analysis_request(self, user_query: str) -> Dict[str, Any]:
        """
        Parse natural language query into structured analysis request
        """
        query_lower = user_query.lower()
        
        analysis_request = {
            'analysis_type': 'descriptive',
            'statistics': [],
            'correlations': [],
            'aggregations': [],
            'target_columns': [],
            'create_visualizations': True,
            'district_level': False
        }
        
        # Detect analysis types
        if any(word in query_lower for word in ['correlation', 'correlate', 'relationship', 'relate']):
            analysis_request['analysis_type'] = 'correlation'
            
            # Detect correlation types
            if 'pearson' in query_lower:
                analysis_request['correlations'].append('pearson')
            if 'spearman' in query_lower:
                analysis_request['correlations'].append('spearman')
            if 'kendall' in query_lower:
                analysis_request['correlations'].append('kendall')
            
            # Default to pearson and spearman if none specified
            if not analysis_request['correlations']:
                analysis_request['correlations'] = ['pearson', 'spearman']
        
        # Detect specific statistics
        if any(word in query_lower for word in ['mean', 'average']):
            analysis_request['statistics'].append('mean')
        if any(word in query_lower for word in ['std', 'standard deviation', 'deviation']):
            analysis_request['statistics'].append('std')
        if 'median' in query_lower:
            analysis_request['statistics'].append('median')
        if any(word in query_lower for word in ['quartile', 'percentile', 'quantile']):
            analysis_request['statistics'].append('quartiles')
        if 'variance' in query_lower:
            analysis_request['statistics'].append('variance')
        if 'skew' in query_lower:
            analysis_request['statistics'].append('skewness')
        if 'kurtosis' in query_lower:
            analysis_request['statistics'].append('kurtosis')
        
        # Default statistics if none specified
        if not analysis_request['statistics']:
            analysis_request['statistics'] = ['mean', 'std', 'median', 'quartiles']
        
        # Detect aggregation levels
        if any(word in query_lower for word in ['district', 'zone', 'area', 'region']):
            analysis_request['district_level'] = True
            analysis_request['aggregations'].append('district')
        if any(word in query_lower for word in ['building', 'block']):
            analysis_request['aggregations'].append('building')
        if 'year' in query_lower or 'time' in query_lower:
            analysis_request['aggregations'].append('temporal')
        
        # Detect target columns
        for key, patterns in self.cache_key_patterns.items():
            if any(pattern in query_lower for pattern in patterns):
                analysis_request['target_columns'].append(key)
        
        # Detect specific column mentions
        column_indicators = ['qheat', 'qcool', 'iod', 'heating', 'cooling', 'energy']
        for indicator in column_indicators:
            if indicator in query_lower:
                analysis_request['target_columns'].append(indicator)
        
        return analysis_request
    
    def _get_suitable_data(self, analysis_request: Dict[str, Any]) -> Optional[pd.DataFrame]:
        """
        Get suitable data from cache based on analysis request - Delegated to DataMapper
        """
        if not self.orchestrator:
            return None
            
        print(f"🔧 DATA ANALYSIS DEBUG: Looking for cached data via DataMapper...")
        
        if hasattr(self.orchestrator, 'data_mapper'):
            # Convert request to query string context if possible, or just pass empty
            # The DataMapper prioritizes recent prediction/filter results which is usually what we want
            return self.orchestrator.data_mapper.get_data_for_analysis()
            
        return None
    
    def _is_suitable_for_analysis(self, df: pd.DataFrame, analysis_request: Dict[str, Any]) -> bool:
        """
        Check if dataframe is suitable for the requested analysis
        """
        if df is None or df.empty:
            return False
        
        # Check for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < 2:  # Need at least 2 numeric columns for correlation
            return False
        
        # Check for target columns if specified
        target_columns = analysis_request.get('target_columns', [])
        if target_columns:
            # Check if any target patterns exist in columns
            df_columns_lower = [col.lower() for col in df.columns]
            for target in target_columns:
                if target in self.cache_key_patterns:
                    patterns = self.cache_key_patterns[target]
                    if any(pattern in ' '.join(df_columns_lower) for pattern in patterns):
                        return True
                elif target.lower() in ' '.join(df_columns_lower):
                    return True
            return False
        
        return True
    
    def _perform_analysis(self, analysis_request: Dict[str, Any], data: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform the actual statistical analysis using consolidated methods
        """
        results = {
            'analysis_type': analysis_request['analysis_type'],
            'data_shape': data.shape,
            'columns_analyzed': [],
            'summary_statistics': {},
            'correlations': {},
            'district_aggregations': {},
            'interpretations': []
        }
        
        # Get numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        results['columns_analyzed'] = numeric_cols
        
        # Filter to relevant columns if specified
        target_columns = analysis_request.get('target_columns', [])
        relevant_cols = []
        if target_columns:
            relevant_cols = self._find_relevant_columns(data, target_columns)
            if relevant_cols:
                numeric_cols = [col for col in numeric_cols if col in relevant_cols]
        
        # Calculate summary statistics
        if analysis_request.get('statistics'):
            stats_res = self.calculate_summary_stats(target_variables=relevant_cols if relevant_cols else None, data=data)
            if "summary_statistics" in stats_res:
                results['summary_statistics'] = stats_res["summary_statistics"]
            elif "comparison" in stats_res:
                 results['summary_statistics'] = stats_res["comparison"]
            else:
                 results['summary_statistics'] = stats_res
        
        # Calculate correlations
        if analysis_request['analysis_type'] == 'correlation' or analysis_request.get('correlations'):
            corr_res = self.calculate_correlations(target_variables=relevant_cols if relevant_cols else None, data=data)
            if "correlations" in corr_res:
                results['correlations'] = corr_res["correlations"]
            else:
                results['correlations'] = corr_res
        
        # District-level aggregations
        if analysis_request.get('district_level') or 'district' in analysis_request.get('aggregations', []):
            results['district_aggregations'] = self.district_aggregation_analysis(data_key=None) # Note: district analysis might need data arg too, but for now it uses cached data. 
            # If data passed to _perform_analysis is different from cached, this might be inconsistent. 
            # But district_aggregation_analysis doesn't accept data arg yet. 
            # Assuming _perform_analysis is mostly used with cached data anyway.
        
        return results
    
    def _find_relevant_columns(self, data: pd.DataFrame, target_columns: List[str]) -> List[str]:
        """
        Find columns in dataframe that match target column patterns
        """
        relevant_cols = []
        df_columns_lower = {col.lower(): col for col in data.columns}
        
        for target in target_columns:
            if target in self.cache_key_patterns:
                patterns = self.cache_key_patterns[target]
                for pattern in patterns:
                    for col_lower, col_original in df_columns_lower.items():
                        if pattern in col_lower:
                            relevant_cols.append(col_original)
            else:
                # Direct column name match
                for col_lower, col_original in df_columns_lower.items():
                    if target.lower() in col_lower:
                        relevant_cols.append(col_original)
        
        return list(set(relevant_cols))
    
    def calculate_summary_stats(self, target_variables: List[str] = None, data_key: str = None, 
                              specific_scenarios: List[str] = None, filter_query: str = None, data: pd.DataFrame = None) -> Dict[str, Any]:
        """
        Calculate summary statistics with optional scenario awareness, variable targeting, and filtering.
        
        Args:
            target_variables: List of specific column names to analyze
            data_key: Specific cache key to analyze, if None uses most recent data
            specific_scenarios: List of specific scenarios to analyze (e.g., ["Baseline"] or ["Modified"])
                                If None, analyzes all available scenarios
            filter_query: Optional pandas query string to filter data (e.g. "uWindow < 1.5")
            data: Optional DataFrame to analyze directly
            
        Returns:
            Statistical summary, separated by scenario if 'scenario' column exists
        """
        if data is None:
            data = self._get_cached_data(data_key) if data_key else self._get_most_recent_data()
        
        if data is None or data.empty:
            return {"error": "No data available for analysis"}

        # Apply filter if provided
        if filter_query:
            # Fix syntax for numeric numeric columns (e.g. 2020_heat -> `2020_heat`)
            # Pandas query requires backticks for columns starting with numbers
            for col in data.columns:
                if str(col)[0].isdigit() and str(col) in filter_query and f"`{col}`" not in filter_query:
                    # Use regex to ensure we're replacing the whole word, not a substring
                    # re is already imported at module level
                    pattern = r'(?<!`)(\b' + re.escape(str(col)) + r'\b)(?!`)'
                    filter_query = re.sub(pattern, f"`{col}`", filter_query)
            
            try:
                data = data.query(filter_query)
                if data.empty:
                    return {"error": f"No data found matching filter: {filter_query}"}
            except Exception as e:
                return {"error": f"Invalid filter query '{filter_query}': {str(e)}"}
        
        # Determine target variables
        if not target_variables:
            numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
            # Filter out ID columns
            target_variables = [col for col in numeric_cols if col not in ['OBJECTID', 'unit_id', 'building_id']]
            if not target_variables:
                return {"error": "No numeric columns found for analysis"}
        else:
            # Validate target variables
            target_variables = [col for col in target_variables if col in data.columns]
            if not target_variables:
                return {"error": "None of the requested variables found in data"}

        # Check for scenario column
        if 'scenario' in data.columns:
            scenarios = data['scenario'].unique()
            if specific_scenarios:
                # Filter scenarios based on specific_scenarios, case-insensitively and with partial matching
                filtered_scenarios = []
                for req_scenario in specific_scenarios:
                    req_lower = req_scenario.lower()
                    for s in scenarios:
                        s_lower = s.lower()
                        # Exact match or partial match (e.g. "modified" matches "modified_1")
                        if req_lower == s_lower or req_lower in s_lower or s_lower in req_lower:
                            if s not in filtered_scenarios:
                                filtered_scenarios.append(s)
                scenarios = filtered_scenarios
            
            if len(scenarios) == 0:
                return {"error": "No matching scenarios found"}
                
            results = {
                "analysis_type": "scenario_aware_summary",
                "scenarios": {},
                "comparison": {}
            }
            
            for scenario in scenarios:
                scenario_data = data[data['scenario'] == scenario]
                
                scenario_stats = {}
                for col in target_variables:
                    series = scenario_data[col].dropna()
                    if len(series) == 0:
                        continue
                    
                    scenario_stats[col] = {
                        "count": int(series.count()),
                        "mean": float(series.mean()),
                        "std": float(series.std()),
                        "median": float(series.median()),
                        "min": float(series.min()),
                        "max": float(series.max()),
                        "q25": float(series.quantile(0.25)),
                        "q75": float(series.quantile(0.75))
                    }
                results["scenarios"][scenario] = scenario_stats
            
            # Calculate changes if we have Baseline and Modified
            baseline_scenario_name = next((s for s in scenarios if 'baseline' in s.lower()), None)
            modified_scenario_name = next((s for s in scenarios if 'modified' in s.lower()), None)

            if baseline_scenario_name and modified_scenario_name:
                comparison = {}
                for var in target_variables:
                    baseline_stats = results["scenarios"].get(baseline_scenario_name, {}).get(var)
                    modified_stats = results["scenarios"].get(modified_scenario_name, {}).get(var)

                    if baseline_stats and modified_stats:
                        baseline_mean = baseline_stats["mean"]
                        modified_mean = modified_stats["mean"]
                        
                        if baseline_mean != 0:
                            pct_change = ((modified_mean - baseline_mean) / baseline_mean) * 100
                        else:
                            pct_change = 0 if modified_mean == 0 else float('inf')
                            
                        comparison[var] = {
                            "baseline_mean": baseline_mean,
                            "modified_mean": modified_mean,
                            "absolute_change": modified_mean - baseline_mean,
                            "percent_change": pct_change
                        }
                results["comparison"] = comparison
                
            return results
        
        else:
            # Standard summary stats without scenarios
            stats_results = {}
            for col in target_variables:
                series = data[col].dropna()
                if len(series) == 0:
                    continue
                
                stats_results[col] = {
                    "count": int(series.count()),
                    "mean": float(series.mean()),
                    "std": float(series.std()),
                    "median": float(series.median()),
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "range": float(series.max() - series.min()),
                    "q25": float(series.quantile(0.25)),
                    "q75": float(series.quantile(0.75)),
                    "iqr": float(series.quantile(0.75) - series.quantile(0.25)),
                    "q10": float(series.quantile(0.10)),
                    "q90": float(series.quantile(0.90)),
                    "variance": float(series.var()),
                    "skewness": float(series.skew()),
                    "kurtosis": float(series.kurtosis()),
                    "coefficient_of_variation": float(series.std() / series.mean()) if series.mean() != 0 else float('inf'),
                    "mode": series.mode().tolist() if not series.mode().empty and len(series.mode()) < 10 else "Multiple/Continuous",
                    "mad": float((series - series.mean()).abs().mean()),
                    "p5": float(series.quantile(0.05)),
                    "p95": float(series.quantile(0.95)),
                    "worst_10_percent": float(series.quantile(0.90)),
                    "count_above_mean": int(series[series > series.mean()].count()),
                    "percent_above_mean": float(series[series > series.mean()].count() / len(series) * 100)
                }
            
            return {"summary_statistics": stats_results}
        



    
    def calculate_correlations(self, target_variables: List[str] = None, data_key: str = None, 
                             method: str = "pearson", specific_scenarios: List[str] = None, data: pd.DataFrame = None) -> Dict[str, Any]:
        """
        Calculate correlations between variables, optionally filtering by scenario or target variables.
        If multiple scenarios exist, calculates correlations separately for each scenario.
        """
        if data is None:
            data = self._get_cached_data(data_key) if data_key else self._get_most_recent_data()
        
        if data is None or data.empty:
            return {"error": "No data available for correlation analysis"}

        # Check if we have scenario column
        has_scenarios = 'scenario' in data.columns
        
        # Determine which scenarios to analyze
        scenarios_to_analyze = []
        if has_scenarios:
            available_scenarios = data['scenario'].unique().tolist()
            
            if specific_scenarios:
                # Filter to requested scenarios with flexible matching
                for req_scenario in specific_scenarios:
                    req_lower = req_scenario.lower()
                    for s in available_scenarios:
                        s_lower = s.lower()
                        if req_lower == s_lower or req_lower in s_lower or s_lower in req_lower:
                            if s not in scenarios_to_analyze:
                                scenarios_to_analyze.append(s)
                
                if not scenarios_to_analyze:
                    return {"error": f"No data found for scenarios: {specific_scenarios}. Available: {available_scenarios}"}
            else:
                scenarios_to_analyze = available_scenarios
        else:
            # No scenario column, treat as single dataset
            scenarios_to_analyze = ["all"]
        
        # Determine variables to analyze
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        # Remove ID columns
        numeric_cols = [col for col in numeric_cols if col not in ['OBJECTID', 'unit_id', 'building_id']]
        
        if target_variables:
            # Filter to requested variables that exist in data
            numeric_cols = [col for col in numeric_cols if col in target_variables]
            # If only 1 target variable, correlate it with all other numeric columns
            if len(numeric_cols) == 1:
                 target = numeric_cols[0]
                 all_numeric = data.select_dtypes(include=[np.number]).columns.tolist()
                 numeric_cols = [col for col in all_numeric if col not in ['OBJECTID', 'unit_id', 'building_id']]
            elif len(numeric_cols) < 2:
                return {"error": "Need at least 2 variables for correlation analysis"}

        if len(numeric_cols) < 2:
            return {"error": "Insufficient numeric data for correlation"}

        # Process each scenario separately
        all_results = {}
        methods = ["pearson", "spearman"] if method == "both" else [method]
        
        for scenario in scenarios_to_analyze:
            # Filter data for this scenario
            if has_scenarios and scenario != "all":
                scenario_data = data[data['scenario'] == scenario]
            else:
                scenario_data = data
            
            scenario_results = {}
            
            for m in methods:
                # Calculate correlation matrix
                corr_matrix = scenario_data[numeric_cols].corr(method=m)
                
                # Get significant pairs for this specific scenario
                significant_pairs = self._find_significant_correlations(
                    scenario_data[numeric_cols], m, scenario=scenario
                )
                
                scenario_results[m] = {
                    "matrix": corr_matrix.to_dict(),
                    "significant_pairs": significant_pairs
                }
            
            all_results[scenario] = scenario_results
        
        # If only one scenario, return it directly (backwards compatible)
        if len(scenarios_to_analyze) == 1:
            single_scenario = scenarios_to_analyze[0]
            return {
                "correlations": all_results[single_scenario],
                "scenarios_analyzed": [single_scenario],
                "method": method
            }
        
        # Multiple scenarios: return all results organized by scenario
        return {
            "correlations_by_scenario": all_results,
            "scenarios_analyzed": scenarios_to_analyze,
            "method": method,
            "multi_scenario": True
        }
    
    def _find_significant_correlations(self, data: pd.DataFrame, method: str, scenario: str = "All Scenarios Combined") -> List[Dict[str, Any]]:
        """
        Find correlations with p-values, avoiding duplicates and self-correlations.
        Returns top 20 correlations by absolute strength, regardless of significance.
        """
        correlation_pairs = []
        columns = data.columns.tolist()
        
        # Use a set to track processed pairs to avoid (A,B) and (B,A) duplicates
        processed_pairs = set()
        
        for i, col1 in enumerate(columns):
            for j, col2 in enumerate(columns[i+1:], i+1): # Start from i+1 to avoid self-correlation and duplicates
                
                # Create a sorted tuple key to ensure (A,B) is treated same as (B,A)
                pair_key = tuple(sorted((col1, col2)))
                if pair_key in processed_pairs:
                    continue
                processed_pairs.add(pair_key)
                
                series1 = data[col1].dropna()
                series2 = data[col2].dropna()
                
                # Align the series
                common_idx = series1.index.intersection(series2.index)
                if len(common_idx) < 3:  # Need at least 3 points
                    continue
                
                s1_aligned = series1.loc[common_idx]
                s2_aligned = series2.loc[common_idx]
                
                # User Request: Exclude correlations between "2 heat" or "2 iod" columns (temporal variations of same metric)
                # Check for matching suffixes in time-series columns (e.g. 2020_iod vs 2025_iod)
                match1 = re.match(r'^\d{4}_(.+)$', col1)
                match2 = re.match(r'^\d{4}_(.+)$', col2)
                
                if match1 and match2 and match1.group(1) == match2.group(1):
                    # Both are time series of the same metric (e.g. both are _iod) -> Skip
                    continue

                try:
                    if method == 'pearson':
                        corr, p_value = pearsonr(s1_aligned, s2_aligned)
                    elif method == 'spearman':
                        corr, p_value = spearmanr(s1_aligned, s2_aligned)
                    elif method == 'kendall':
                        corr, p_value = kendalltau(s1_aligned, s2_aligned)
                    else:
                        continue
                    
                    # Determine significance label
                    if p_value < 0.001:
                        sig_label = 'very_high'
                    elif p_value < 0.01:
                        sig_label = 'high'
                    elif p_value < 0.05:
                        sig_label = 'moderate'
                    else:
                        sig_label = 'not_significant'
                        
                    correlation_pairs.append({
                        'variable1': col1,
                        'variable2': col2,
                        'correlation': float(corr),
                        'p_value': float(p_value),
                        'significance': sig_label,
                        'strength': "strong" if abs(corr) > 0.7 else "moderate" if abs(corr) > 0.3 else "weak",
                        'scenario': scenario
                    })
                        
                except Exception as e:
                    logging.warning(f"Correlation calculation failed for {col1} vs {col2}: {e}")
                    continue
        
        # User Request: Sort by variable name, not strength
        # Sort by variable1 then variable2
        correlation_pairs.sort(key=lambda x: (x['variable1'], x['variable2']))
        
        # Return all calculated pairs (limit to 2000 for safety)
        return correlation_pairs[:2000]


    
    def detect_outliers(self, target_variables: List[str] = None, data_key: str = None, method: str = 'iqr', data: pd.DataFrame = None) -> Dict[str, Any]:
        """
        Detect outliers in the data using IQR or Z-score method.
        """
        if data is None:
            data = self._get_cached_data(data_key) if data_key else self._get_most_recent_data()
        
        if data is None or data.empty:
            return {"error": "No data available for outlier detection"}
            
        # Determine target variables
        if not target_variables:
            numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
            target_variables = [col for col in numeric_cols if col not in ['OBJECTID', 'unit_id', 'building_id']]
        else:
            target_variables = [col for col in target_variables if col in data.columns]
            
        results = {
            "method": method,
            "outliers_detected": {}
        }
        
        for col in target_variables:
            series = data[col].dropna()
            if series.empty:
                continue
                
            outliers = []
            if method == 'iqr':
                Q1 = series.quantile(0.25)
                Q3 = series.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outlier_mask = (series < lower_bound) | (series > upper_bound)
                outliers = series[outlier_mask]
                
                # Get IDs for filtration (prioritize unit_id -> building_id -> OBJECTID)
                outlier_ids = []
                id_type = "index"
                
                if 'unit_id' in data.columns:
                    outlier_ids = data.loc[outliers.index, 'unit_id'].tolist()
                    id_type = "unit_id"
                elif 'building_id' in data.columns:
                    outlier_ids = data.loc[outliers.index, 'building_id'].tolist()
                    id_type = "building_id"
                elif 'OBJECTID' in data.columns:
                    outlier_ids = data.loc[outliers.index, 'OBJECTID'].tolist()
                    id_type = "OBJECTID"
                
                # Create detailed list with all available IDs
                outlier_details = []
                for idx, val in outliers.items():
                    detail = {"value": float(val)}
                    if 'unit_id' in data.columns:
                        detail['unit_id'] = data.loc[idx, 'unit_id']
                    if 'building_id' in data.columns:
                        detail['building_id'] = data.loc[idx, 'building_id']
                    if 'OBJECTID' in data.columns:
                        detail['OBJECTID'] = data.loc[idx, 'OBJECTID']
                    outlier_details.append(detail)
                
                results["outliers_detected"][col] = {
                    "count": int(len(outliers)),
                    "percentage": float(len(outliers) / len(series) * 100),
                    "lower_bound": float(lower_bound),
                    "upper_bound": float(upper_bound),
                    "min_outlier": float(outliers.min()) if not outliers.empty else None,
                    "max_outlier": float(outliers.max()) if not outliers.empty else None,
                    "indices": outliers.index.tolist()[:100],
                    "outlier_ids": outlier_ids,
                    "id_type": id_type,
                    "details": outlier_details[:50]
                }
            elif method == 'zscore':
                z_scores = np.abs(stats.zscore(series))
                outliers = series[z_scores > 3]
                
                # Get IDs for filtration
                outlier_ids = []
                id_type = "index"
                if 'unit_id' in data.columns:
                    outlier_ids = data.loc[outliers.index, 'unit_id'].tolist()
                    id_type = "unit_id"
                elif 'building_id' in data.columns:
                    outlier_ids = data.loc[outliers.index, 'building_id'].tolist()
                    id_type = "building_id"
                
                results["outliers_detected"][col] = {
                    "count": int(len(outliers)),
                    "percentage": float(len(outliers) / len(series) * 100),
                    "threshold": 3,
                    "min_outlier": float(outliers.min()) if not outliers.empty else None,
                    "max_outlier": float(outliers.max()) if not outliers.empty else None,
                    "indices": outliers.index.tolist()[:100],
                    "outlier_ids": outlier_ids,
                    "id_type": id_type
                }
                
        return results

    def calculate_energy_savings(self, variable_pattern: str = "Qheating", start_year: int = 2020, end_year: int = 2050, data: pd.DataFrame = None) -> Dict[str, Any]:
        """
        Calculate percentage reduction in mean energy values between baseline and modified scenarios.
        """
        if data is None:
            data = self._get_most_recent_data()
            
        if data is None or data.empty:
            return {"error": "No data available for energy savings analysis"}
            
        if 'scenario' not in data.columns:
            return {"error": "Data does not contain 'scenario' column, cannot compare baseline vs modified"}
            
        scenarios = data['scenario'].unique()
        baseline_name = next((s for s in scenarios if 'baseline' in s.lower()), None)
        modified_name = next((s for s in scenarios if 'modified' in s.lower() or 'retrofit' in s.lower()), None)
        
        if not baseline_name or not modified_name:
            return {"error": f"Could not identify baseline and modified scenarios. Found: {scenarios}"}
            
        baseline_data = data[data['scenario'] == baseline_name]
        modified_data = data[data['scenario'] == modified_name]
        
        results = {
            "analysis_type": "energy_savings",
            "variable_pattern": variable_pattern,
            "period": f"{start_year}-{end_year}",
            "yearly_savings": {},
            "overall_reduction": None
        }
        
        total_baseline = 0
        total_modified = 0
        count = 0
        
        # Find columns matching the pattern and year range
        # Assuming columns format like "2020_heat", "2020_Qheating", etc.
        # The user said "Qheating", but columns might be "2020_heat" based on previous code.
        # Let's try to match years.
        
        years = range(start_year, end_year + 1, 5) # Assuming 5 year steps based on typical data
        
        for year in years:
            # Try to find column for this year
            year_cols = [col for col in data.columns if str(year) in col and variable_pattern.lower() in col.lower()]
            # Also check for "heat" if pattern is Qheating, as per variable mapping
            if variable_pattern.lower() == "qheating":
                 year_cols.extend([col for col in data.columns if str(year) in col and "heat" in col.lower() and "iod" not in col.lower()])
            
            # Deduplicate
            year_cols = list(set(year_cols))
            
            if not year_cols:
                continue
                
            col = year_cols[0] # Take the first match
            
            b_mean = baseline_data[col].mean()
            m_mean = modified_data[col].mean()
            
            if pd.notna(b_mean) and pd.notna(m_mean):
                pct_reduction = ((b_mean - m_mean) / b_mean) * 100 if b_mean != 0 else 0
                results["yearly_savings"][year] = {
                    "baseline_mean": float(b_mean),
                    "modified_mean": float(m_mean),
                    "reduction_percentage": float(pct_reduction),
                    "absolute_reduction": float(b_mean - m_mean)
                }
                total_baseline += b_mean
                total_modified += m_mean
                count += 1
                
        if count > 0:
            avg_baseline = total_baseline / count
            avg_modified = total_modified / count
            results["overall_reduction"] = {
                "mean_baseline_over_period": float(avg_baseline),
                "mean_modified_over_period": float(avg_modified),
                "total_percentage_reduction": float(((avg_baseline - avg_modified) / avg_baseline) * 100) if avg_baseline != 0 else 0
            }
            
        return results

    def calculate_yearly_change(self, variable_pattern: str = "Qheating", start_year: int = 2020, end_year: int = 2080, data: pd.DataFrame = None) -> Dict[str, Any]:
        """
        Calculate year-to-year rate of change (%) in overall district values.
        """
        if data is None:
            data = self._get_most_recent_data()
            
        if data is None or data.empty:
            return {"error": "No data available for yearly change analysis"}
            
        # If scenarios exist, we might want to do this for each scenario or just one.
        # Default to doing it for all scenarios found.
        
        scenarios = data['scenario'].unique() if 'scenario' in data.columns else ["All Data"]
        
        results = {
            "analysis_type": "yearly_rate_of_change",
            "variable_pattern": variable_pattern,
            "period": f"{start_year}-{end_year}",
            "scenarios": {}
        }
        
        # Handle None values for years
        if start_year is None:
            start_year = 2020
        if end_year is None:
            end_year = 2080
            
        # If data is available, try to detect year range from columns
        if data is not None and not data.empty:
            import re
            years_in_cols = []
            for col in data.columns:
                matches = re.findall(r'(20\d{2})', str(col))
                for match in matches:
                    years_in_cols.append(int(match))
            
            if years_in_cols:
                if start_year is None or start_year < min(years_in_cols):
                    start_year = min(years_in_cols)
                if end_year is None or end_year > max(years_in_cols):
                    end_year = max(years_in_cols)
        
        # Ensure years are integers
        start_year = int(start_year)
        end_year = int(end_year)

        # Determine step size - check if we have annual data or 5-year steps
        step = 5
        if data is not None:
            # Check if we have consecutive years
            has_consecutive = False
            for y in range(start_year, end_year):
                col_y = next((c for c in data.columns if str(y) in c), None)
                col_y1 = next((c for c in data.columns if str(y+1) in c), None)
                if col_y and col_y1:
                    has_consecutive = True
                    break
            if has_consecutive:
                step = 1

        years = sorted(list(range(start_year, end_year + 1, step)))
        
        for scenario in scenarios:
            scenario_data = data[data['scenario'] == scenario] if 'scenario' in data.columns else data
            
            scenario_res = {
                "yearly_means": {},
                "rate_of_change": {}
            }
            
            previous_mean = None
            previous_year = None
            
            for year in years:
                 # Try to find column for this year
                year_cols = [col for col in data.columns if str(year) in col and variable_pattern.lower() in col.lower()]
                if variable_pattern.lower() == "qheating":
                     year_cols.extend([col for col in data.columns if str(year) in col and "heat" in col.lower() and "iod" not in col.lower()])
                
                year_cols = list(set(year_cols))
                
                if not year_cols:
                    continue
                    
                col = year_cols[0]
                current_mean = scenario_data[col].mean()
                
                if pd.notna(current_mean):
                    scenario_res["yearly_means"][year] = float(current_mean)
                    
                    if previous_mean is not None and previous_mean != 0:
                        # Calculate rate of change from previous step
                        change = ((current_mean - previous_mean) / previous_mean) * 100
                        scenario_res["rate_of_change"][f"{previous_year}-{year}"] = float(change)
                    
                    previous_mean = current_mean
                    previous_year = year
            
            results["scenarios"][scenario] = scenario_res
            
        return results

    

    
    def district_aggregation_analysis(self, data_key: str = None, groupby_col: str = "auto") -> Dict[str, Any]:
        """
        Advanced district-level analysis with statistical comparisons
        
        Args:
            data_key: Specific cache key to analyze, if None uses most recent data
            groupby_col: Column to group by, "auto" for automatic detection
            
        Returns:
            Comprehensive district-level analysis
        """
        data = self._get_cached_data(data_key) if data_key else self._get_most_recent_data()
        
        if data is None or data.empty:
            return {"error": "No data available for district analysis"}
        
        # Auto-detect grouping column
        if groupby_col == "auto":
            location_cols = [col for col in data.columns if any(x in col.lower() 
                            for x in ['district', 'zone', 'building_id', 'block'])]
            
            if not location_cols:
                # Try to derive district from unit_id
                if 'unit_id' in data.columns:
                    data = data.copy()
                    data['district_derived'] = data['unit_id'].str.split('_').str[0] + '_' + data['unit_id'].str.split('_').str[1]
                    groupby_col = 'district_derived'
                elif 'building_id' in data.columns:
                    groupby_col = 'building_id'
                else:
                    return {"error": "No suitable grouping column found for district analysis"}
            else:
                groupby_col = location_cols[0]
        
        if groupby_col not in data.columns:
            return {"error": f"Grouping column '{groupby_col}' not found in data"}
        
        # Energy columns for analysis
        energy_cols = [col for col in data.columns if any(x in col.lower() 
                       for x in ['qheat', 'qcool', 'iod', 'energy'])]
        
        district_results = {}
        
        for energy_col in energy_cols:
            if energy_col in data.columns:
                grouped = data.groupby(groupby_col)[energy_col]
                
                district_stats = {
                    "basic_statistics": {
                        "mean": grouped.mean().to_dict(),
                        "std": grouped.std().to_dict(), 
                        "median": grouped.median().to_dict(),
                        "count": grouped.count().to_dict(),
                        "min": grouped.min().to_dict(),
                        "max": grouped.max().to_dict()
                    }
                }
                
                # District rankings
                mean_values = grouped.mean().sort_values(ascending=False)
                district_stats["rankings"] = {
                    "highest_consumption": mean_values.head(5).to_dict(),
                    "lowest_consumption": mean_values.tail(5).to_dict(),
                    "district_percentiles": grouped.mean().rank(pct=True).to_dict(),
                    "performance_categories": self._categorize_district_performance(grouped.mean())
                }
                
                # Statistical comparisons between districts
                district_stats["statistical_comparisons"] = self._compare_districts_statistically(data, groupby_col, energy_col)
                
                # Efficiency analysis
                district_stats["efficiency_analysis"] = {
                    "coefficient_of_variation": (grouped.std() / grouped.mean()).to_dict(),
                    "energy_inequality": self._calculate_energy_inequality(grouped),
                    "outlier_districts": self._identify_outlier_districts(grouped.mean())
                }
                
                district_results[energy_col] = district_stats
        
        return {
            "district_analysis": district_results,
            "grouping_column": groupby_col,
            "number_of_districts": data[groupby_col].nunique(),
            "total_buildings": len(data),
            "total_buildings": len(data)
        }
    
    def _categorize_district_performance(self, district_means: pd.Series) -> Dict[str, List[str]]:
        """Categorize districts by performance levels"""
        q25, q75 = district_means.quantile(0.25), district_means.quantile(0.75)
        
        return {
            "high_performance": district_means[district_means <= q25].index.tolist(),
            "average_performance": district_means[(district_means > q25) & (district_means < q75)].index.tolist(),
            "low_performance": district_means[district_means >= q75].index.tolist()
        }
    
    def _compare_districts_statistically(self, data: pd.DataFrame, groupby_col: str, energy_col: str) -> Dict[str, Any]:
        """Perform statistical tests between districts"""
        from scipy.stats import f_oneway, kruskal
        
        try:
            groups = [group[energy_col].dropna() for name, group in data.groupby(groupby_col)]
            groups = [g for g in groups if len(g) > 1]  # Filter out groups with <= 1 observation
            
            if len(groups) < 2:
                return {"error": "Need at least 2 districts with sufficient data for comparison"}
            
            # ANOVA test
            f_stat, f_p_value = f_oneway(*groups)
            
            # Kruskal-Wallis test (non-parametric alternative)
            h_stat, h_p_value = kruskal(*groups)
            
            return {
                "anova_test": {
                    "f_statistic": round(f_stat, 4),
                    "p_value": round(f_p_value, 6),
                    "significant_difference": f_p_value < 0.05,
                    "significant_difference": f_p_value < 0.05
                },
                "kruskal_wallis_test": {
                    "h_statistic": round(h_stat, 4),
                    "p_value": round(h_p_value, 6),
                    "significant_difference": h_p_value < 0.05
                },
                "number_of_groups_compared": len(groups)
            }
        except Exception as e:
            return {"error": f"Statistical comparison failed: {str(e)}"}
    
    def _calculate_energy_inequality(self, grouped_series: pd.core.groupby.SeriesGroupBy) -> Dict[str, float]:
        """Calculate energy inequality metrics across districts"""
        means = grouped_series.mean()
        
        # Gini coefficient approximation
        sorted_means = np.sort(means.values)
        n = len(sorted_means)
        cumsum = np.cumsum(sorted_means)
        gini = (n + 1 - 2 * np.sum(cumsum) / cumsum[-1]) / n if cumsum[-1] > 0 else 0
        
        return {
            "gini_coefficient": round(gini, 4),
            "energy_ratio_90_10": round(means.quantile(0.9) / means.quantile(0.1), 2) if means.quantile(0.1) > 0 else float('inf'),
            "coefficient_of_variation": round(means.std() / means.mean(), 4) if means.mean() > 0 else 0
        }
    
    def _identify_outlier_districts(self, district_means: pd.Series) -> Dict[str, List[str]]:
        """Identify outlier districts using IQR method"""
        q1, q3 = district_means.quantile(0.25), district_means.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        return {
            "high_outliers": district_means[district_means > upper_bound].index.tolist(),
            "low_outliers": district_means[district_means < lower_bound].index.tolist()
        }
    

    
    def analyze_cached_data(self, analysis_type: str, **kwargs) -> Dict[str, Any]:
        """
        Main tool-callable interface for comprehensive statistical analysis
        
        Args:
            analysis_type: Type of analysis to perform
                - "summary_stats": Comprehensive summary statistics
                - "correlation": Advanced correlation analysis  
                - "energy_performance": Energy-specific performance analysis
                - "district_analysis": District-level aggregation analysis
                - "mlp_correlations": MLP model feature correlations
                - "comprehensive": Run all analysis types
            **kwargs: Additional arguments for specific analysis types
            
        Returns:
            Analysis results with success status and cached data key
        """
        analysis_functions = {
            "summary_stats": self.calculate_summary_stats,
            "correlation": self.calculate_correlations,
            "both_correlation_methods": lambda **kwargs: self.calculate_correlations(method="both", **kwargs),
            "pearson_correlation": lambda **kwargs: self.calculate_correlations(method="pearson", **kwargs),
            "spearman_correlation": lambda **kwargs: self.calculate_correlations(method="spearman", **kwargs),
            "detect_outliers": self.detect_outliers,
            "calculate_energy_savings": self.calculate_energy_savings,
            "calculate_yearly_change": self.calculate_yearly_change,
            "district_analysis": self.district_aggregation_analysis,
            "mlp_correlations": self.calculate_correlations,
            "comprehensive": self._run_comprehensive_analysis,
            "smart_analysis": self.smart_analysis_agent
        }
        
        if analysis_type not in analysis_functions:
            return {
                "success": False,
                "error": f"Unknown analysis type: {analysis_type}",
                "available_types": list(analysis_functions.keys())
            }
        
        try:
            result = analysis_functions[analysis_type](**kwargs)
            
            # Check for error in result
            if isinstance(result, dict) and "error" in result:
                return {
                    "success": False,
                    "error": result["error"],
                    "analysis_type": analysis_type
                }
            
            # Cache the analysis results with semantic key
            cache_key = self._cache_analysis_result(result, analysis_type, kwargs)
            
            return {
                "success": True,
                "analysis_type": analysis_type,
                "results": result,
                "cached_as": cache_key,
                "data_summary": {k: type(v).__name__ for k, v in result.items()} if isinstance(result, dict) else str(type(result))
            }
        
        except Exception as e:
            logging.error(f"Analysis tool error for {analysis_type}: {e}")
            return {
                "success": False,
                "error": str(e),
                "analysis_type": analysis_type,
                "suggestion": "Please check your data format or try a different analysis type"
            }
    
    def _run_comprehensive_analysis(self, **kwargs) -> Dict[str, Any]:
        """Run all analysis types and return comprehensive results"""
        comprehensive_results = {
            "analysis_timestamp": pd.Timestamp.now().isoformat(),
            "data_overview": {},
            "summary_statistics": {},
            "correlation_analysis": {},
            "district_analysis": {}
        }
        
        try:
            # Get data overview
            data_key = kwargs.get('data_key')
            data = self._get_cached_data(data_key) if data_key else self._get_most_recent_data()
            if data is not None:
                comprehensive_results["data_overview"] = {
                    "shape": data.shape,
                    "columns": data.columns.tolist(),
                    "numeric_columns": data.select_dtypes(include=[np.number]).columns.tolist(),
                    "missing_values": data.isnull().sum().to_dict()
                }
            
            # Run each analysis - only pass expected parameters
            comprehensive_results["summary_statistics"] = self.calculate_summary_stats(data_key=data_key)
            comprehensive_results["correlation_analysis"] = self.calculate_correlations(data_key=data_key)
            comprehensive_results["district_analysis"] = self.district_aggregation_analysis(data_key=data_key)
            
            # Generate overall insights
            insights = []
            if "data_overview" in comprehensive_results:
                shape = comprehensive_results["data_overview"].get("shape", (0, 0))
                insights.append(f"Analyzed dataset with {shape[0]} rows and {shape[1]} columns")
            
            if "correlation_analysis" in comprehensive_results:
                corrs = comprehensive_results["correlation_analysis"].get("correlations", {})
                if corrs:
                    insights.append(f"Calculated correlations for {len(corrs)} variables")

            comprehensive_results["overall_insights"] = insights
            
        except Exception as e:
            comprehensive_results["error"] = f"Comprehensive analysis failed: {str(e)}"
        
        return comprehensive_results
    

    
    def _get_cached_data(self, data_key: str = None) -> Optional[pd.DataFrame]:
        """Get data from cache using data mapper"""
        if not self.orchestrator:
            return None
        
        if hasattr(self.orchestrator, 'data_mapper'):
            # Use DataMapper to get analysis-ready data
            return self.orchestrator.data_mapper.get_data_for_analysis()
        
        return None
    
    def _extract_prediction_dataframe(self, raw_result: dict) -> Optional[pd.DataFrame]:
        """Extract and combine DataFrames from prediction tool's raw result structure with building characteristics"""
        try:
            # Extract baseline and modified DataFrames (energy predictions only)
            baseline_df = raw_result.get('baseline_df')
            modified_df_list = raw_result.get('modified_df_list', [])
            
            # Extract building characteristics separately
            baseline_chars = raw_result.get('baseline_building_characteristics')
            modified_chars = raw_result.get('modified_building_characteristics')
            
            # Create a combined DataFrame for correlation analysis
            combined_data = []
            
            # Add baseline data with scenario label
            if isinstance(baseline_df, pd.DataFrame) and not baseline_df.empty:
                baseline_copy = baseline_df.copy()
                # Ensure unit_id is a column
                if 'unit_id' not in baseline_copy.columns:
                    try:
                        baseline_copy = baseline_copy.reset_index()
                        # If reset_index created 'index' column and still no 'unit_id', rename it
                        if 'unit_id' not in baseline_copy.columns and 'index' in baseline_copy.columns:
                            baseline_copy = baseline_copy.rename(columns={'index': 'unit_id'})
                    except Exception as e:
                        print(f"⚠️ BASELINE PROCESSING: Error processing index: {e}")
                        # Skip this baseline if we can't process it
                        baseline_copy = None
                
                if baseline_copy is not None:
                    baseline_copy['scenario'] = 'baseline'
                    
                    # Merge with baseline building characteristics if available
                    if isinstance(baseline_chars, pd.DataFrame) and not baseline_chars.empty:
                        merge_cols = ['unit_id', 'building_id']
                        available_merge_cols = [col for col in merge_cols if col in baseline_copy.columns and col in baseline_chars.columns]
                        if available_merge_cols:
                            baseline_copy = baseline_copy.merge(baseline_chars, on=available_merge_cols, how='left', suffixes=('', '_char'))
                    
                    combined_data.append(baseline_copy)
            
            # Add modified data with scenario labels
            if modified_df_list:
                for i, modified_df in enumerate(modified_df_list):
                    if isinstance(modified_df, pd.DataFrame) and not modified_df.empty:
                        modified_copy = modified_df.copy()
                        # Ensure unit_id is a column
                        if 'unit_id' not in modified_copy.columns:
                            try:
                                modified_copy = modified_copy.reset_index()
                                # Rename index to unit_id if needed
                                if 'unit_id' not in modified_copy.columns and 'index' in modified_copy.columns:
                                    modified_copy = modified_copy.rename(columns={'index': 'unit_id'})
                                elif 'unit_id' not in modified_copy.columns:
                                    # Use proper column renaming instead of direct assignment
                                    old_cols = list(modified_copy.columns)
                                    new_cols = ['unit_id'] + old_cols[1:] if len(old_cols) > 0 else ['unit_id']
                                    modified_copy.columns = new_cols
                            except Exception as e:
                                print(f"⚠️ MODIFIED PROCESSING: Error processing index: {e}")
                                # Skip this modified data if we can't process it
                                continue
                                
                        modified_copy['scenario'] = f'modified_{i+1}'
                        
                        # Merge with modified building characteristics if available
                        if isinstance(modified_chars, pd.DataFrame) and not modified_chars.empty:
                            # Filter to this specific modification scenario
                            scenario_chars = modified_chars[modified_chars.get('modification_scenario', 1) == i + 1]
                            if not scenario_chars.empty:
                                # Remove the scenario column to avoid conflicts
                                scenario_chars = scenario_chars.drop('modification_scenario', axis=1, errors='ignore')
                                merge_cols = ['unit_id', 'building_id']
                                available_merge_cols = [col for col in merge_cols if col in modified_copy.columns and col in scenario_chars.columns]
                                if available_merge_cols:
                                    modified_copy = modified_copy.merge(scenario_chars, on=available_merge_cols, how='left', suffixes=('', '_char'))
                        
                        combined_data.append(modified_copy)
            
            # Combine all DataFrames
            if combined_data:
                combined_df = pd.concat(combined_data, ignore_index=True)
                print(f"📊 ANALYSIS: Combined prediction data with building characteristics - {len(combined_df)} rows, {len(combined_df.columns)} columns")
                print(f"📊 ANALYSIS: Scenarios: {combined_df['scenario'].unique()}")
                return combined_df
            else:
                print("📊 ANALYSIS: No valid DataFrames found in prediction result")
                return None
                
        except Exception as e:
            print(f"📊 ANALYSIS: Error extracting prediction DataFrames: {e}")
            return None
    
    def _get_most_recent_data(self) -> Optional[pd.DataFrame]:
        """Get the most recently cached data"""
        if not self.orchestrator:
            print("❌ DATA ACCESS: No orchestrator available")
            return None
        
        # Check data mapper first (most recent approach)
        if hasattr(self.orchestrator, 'data_mapper') and self.orchestrator.data_mapper:
            # Use the centralized logic in DataMapper to get the best data for analysis
            # This handles merging prediction results with input features automatically
            data = self.orchestrator.data_mapper.get_data_for_analysis()
            if data is not None and isinstance(data, pd.DataFrame):
                print(f"🔍 ANALYSIS: Using data from DataMapper ({data.shape})")
                return data
        
        # Check last_result_data first
        if hasattr(self.orchestrator, 'last_result_data') and self.orchestrator.last_result_data is not None:
            last_result = self.orchestrator.last_result_data
            
            if isinstance(last_result, pd.DataFrame):
                return last_result
            elif isinstance(last_result, dict):
                # Check for prediction tool's raw_result structure
                if 'raw_result' in last_result:
                    return self._extract_prediction_dataframe(last_result['raw_result'])
                
                # Check for direct data key
                if 'data' in last_result and isinstance(last_result['data'], pd.DataFrame):
                    return last_result['data']
        
        # Check session_data for most recent DataFrame
        if hasattr(self.orchestrator, 'session_data'):
            for key, value in reversed(list(self.orchestrator.session_data.items())):
                if isinstance(value, pd.DataFrame):
                    return value
                elif isinstance(value, dict):
                    # Handle prediction tool's new data structure
                    if 'raw_result' in value:
                        result = self._extract_prediction_dataframe(value['raw_result'])
                        if result is not None:
                            return result
                    elif 'data' in value and isinstance(value['data'], pd.DataFrame):
                        return value['data']
        
        return None
    
    def _cache_analysis_result(self, result: Dict[str, Any], analysis_type: str, kwargs: Dict[str, Any]) -> str:
        """Cache analysis results with semantic key"""
        if not self.orchestrator or not hasattr(self.orchestrator, 'session_data'):
            return "no_cache"
        
        # Generate semantic cache key
        cache_key = f"analysis_{analysis_type}_{len(self.orchestrator.session_data)}"
        
        # Enhanced semantic key based on analysis type
        if analysis_type == "mlp_correlations" and "target_years" in kwargs:
            years_str = "_".join(kwargs["target_years"][:3])  # First 3 years
            cache_key = f"analysis_mlp_correlations_{years_str}"
        elif analysis_type == "district_analysis":
            cache_key = f"analysis_district_aggregation"
        elif analysis_type == "correlation":
            # Accept both 'method' and 'correlation_type' for backwards compatibility
            method = kwargs.get("method") or kwargs.get("correlation_type", "both")
            cache_key = f"analysis_{method}_correlations"
        
        # Store with metadata
        self.orchestrator.session_data[cache_key] = {
            'type': 'statistical_analysis',
            'analysis_type': analysis_type,
            'results': result,
            'timestamp': pd.Timestamp.now().isoformat(),
            'parameters': kwargs
        }
        
        # Also update last_result_data for easy access
        self.orchestrator.last_result_data = {
            'type': 'analysis',
            'analysis_type': analysis_type,
            'data': result,
            'raw_result': result
        }
        
        return cache_key
    
    def _calculate_district_aggregations(self, data: pd.DataFrame, numeric_cols: List[str]) -> Dict[str, Any]:
        """
        Legacy method - calls district_aggregation_analysis for backwards compatibility
        """
        return self.district_aggregation_analysis()
    
    def _interpret_correlations(self, correlations: Dict[str, Any], columns: List[str]) -> List[str]:
        """
        Generate human-readable interpretations of correlations
        """
        interpretations = []
        
        for method, corr_data in correlations.items():
            significant_pairs = corr_data.get('significant_pairs', [])
            
            if significant_pairs:
                interpretations.append(f"Found {len(significant_pairs)} statistically significant {method} correlations:")
                
                # Highlight top correlations
                for pair in significant_pairs[:3]:  # Top 3
                    var1, var2 = pair['variable1'], pair['variable2']
                    corr = pair['correlation']
                    strength = pair['strength']
                    significance = pair['significance']
                    
                    direction = "positive" if corr > 0 else "negative"
                    interpretations.append(
                        f"• {var1} and {var2}: {strength} {direction} correlation "
                        f"(r={corr:.3f}, {significance} significance)"
                    )
        
        return interpretations
    
    def _cache_analysis_results(self, results: Dict[str, Any], user_query: str):
        """
        Cache analysis results for future use
        """
        if self.orchestrator and hasattr(self.orchestrator, 'session_data'):
            cache_key = f"analysis_result_{len(self.orchestrator.session_data)}"
            self.orchestrator.session_data[cache_key] = {
                'type': 'statistical_analysis',
                'query': user_query,
                'results': results,
                'timestamp': pd.Timestamp.now().isoformat()
            }
            
            # Also update last_result_data
            self.orchestrator.last_result_data = {
                'type': 'analysis',
                'data': results,
                'raw_result': results
            }

    # Smart Analysis Tools for LangGraph Tool Calling - Using Bound Methods
    def _create_column_finder_tool(self):
        """Create bound column finder tool for LLM"""
        @tool("find_columns", args_schema=ColumnFinderInput)
        def find_columns(pattern: str, data_info: str) -> Dict[str, Any]:
            """Find columns matching a pattern (e.g., 'iod', 'heat', 'cool') in the current dataset"""
            if self.current_data is None:
                return {"error": "No data available for analysis"}
            
            try:
                pattern_lower = pattern.lower()
                matching_cols = [col for col in self.current_data.columns if pattern_lower in col.lower()]
                
                return {"success": True, "matching_columns": matching_cols}
            except Exception as e:
                return {"error": f"Column search failed: {str(e)}"}
        
        return find_columns
    

    
    def _create_summary_stats_tool(self):
        """Create bound summary statistics tool with variable targeting and scenario awareness"""
        @tool(args_schema=SummaryStatsInput)
        def summary_stats(query: str, data_key: str = None, target_variables: List[str] = None, 
                         specific_scenarios: List[str] = None, filter_query: str = None) -> Dict[str, Any]:
            """Generate summary statistics for specific variables or all numeric variables with scenario awareness and optional filtering.
            
            Args:
                query: Description of what statistics are needed
                data_key: Specific data source (optional)
                target_variables: List of specific variables to analyze (e.g., ["boilerEfficiency", "uWall"])
                specific_scenarios: List of specific scenarios to analyze (e.g., ["Baseline"], ["Modified"], or both)
                filter_query: Optional pandas query string to filter data (e.g. "uWindow < 1.5")
                
            This tool always uses scenario-aware analysis. If no scenarios exist, it falls back to combined analysis.
            If specific_scenarios is provided, only analyzes those scenarios (e.g., ["Baseline"] for baseline only).
            Essential for queries like "baseline summary statistics", "modified scenario stats", or "compare all scenarios"."""
            
            return self.calculate_summary_stats(target_variables=target_variables, 
                                              data_key=data_key,
                                              specific_scenarios=specific_scenarios,
                                              filter_query=filter_query)
        return summary_stats
    
    def _create_correlation_tool(self):
        """Create bound correlation analysis tool"""
        @tool(args_schema=CorrelationInput)
        def correlation_analysis(query: str, data_key: str = None, target_variables: List[str] = None,
                               method: str = "pearson", specific_scenarios: List[str] = None) -> Dict[str, Any]:
            """Perform correlation analysis between variables.
            
            Args:
                query: Description of correlation analysis needed
                data_key: Specific data source (optional)
                target_variables: List of specific variables to correlate. If provided, calculates correlations 
                                between these variables and all other numeric columns.
                method: Correlation method ("pearson", "spearman", or "both"). Defaults to "pearson".
                specific_scenarios: List of scenarios to analyze separately (e.g., ["Baseline"])
            
            Calculates correlations between variables. Can handle specific target variables, different correlation methods,
            and separate analysis for different scenarios (baseline vs modified)."""
            
            return self.calculate_correlations(data_key=data_key, target_variables=target_variables,
                                            method=method, specific_scenarios=specific_scenarios)
        return correlation_analysis
    
    def _create_outlier_detection_tool(self):
        """Create bound outlier detection tool"""
        @tool(args_schema=OutlierDetectionInput)
        def detect_outliers(target_variables: List[str] = None, method: str = 'iqr') -> Dict[str, Any]:
            """Detect outliers in the data using IQR or Z-score method.
            
            Args:
                target_variables: List of variables to check for outliers.
                method: Method to use ('iqr' or 'zscore'). Default is 'iqr'.
            """
            return self.detect_outliers(target_variables=target_variables, method=method)
        return detect_outliers

    def _create_energy_savings_tool(self):
        """Create bound energy savings analysis tool"""
        @tool(args_schema=EnergySavingsInput)
        def calculate_energy_savings(variable_pattern: str = "Qheating", start_year: int = None, end_year: int = None) -> Dict[str, Any]:
            """Calculate energy savings/reduction between scenarios.
            
            Args:
                variable_pattern: Pattern to match variable (e.g., "Qheating", "iod"). Default "Qheating".
                start_year: Start year (optional).
                end_year: End year (optional).
            """
            return self.calculate_energy_savings(variable_pattern=variable_pattern, start_year=start_year, end_year=end_year)
        return calculate_energy_savings

    def _create_yearly_change_tool(self):
        """Create bound yearly rate of change analysis tool"""
        @tool(args_schema=YearlyChangeInput)
        def calculate_yearly_change(variable_pattern: str = "Qheating", start_year: int = None, end_year: int = None) -> Dict[str, Any]:
            """Calculate year-to-year rate of change (%) in overall district values.
            
            Args:
                variable_pattern: Pattern to match variable (e.g., "Qheating"). Default "Qheating".
                start_year: Start year (optional).
                end_year: End year (optional).
            """
            return self.calculate_yearly_change(variable_pattern=variable_pattern, start_year=start_year, end_year=end_year)
        return calculate_yearly_change
               
    def smart_analysis_agent(self, user_query: str, data_key: str = None, data: pd.DataFrame = None, **kwargs) -> Dict[str, Any]:
        """
        Smart analysis agent that uses LLM to understand user intent and call appropriate tools.
        
        Args:
            user_query: Natural language query from user
            data_key: Optional data source key
            data: Optional dataframe to analyze directly
            
        Returns:
            Analysis results based on LLM's understanding of user intent
        """
        try:
            # Use langgraph as langchain.agents is unstable in this environment
            from langgraph.prebuilt import create_react_agent
            from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
            
            # Set current data for bound tools to access
            if data is None:
                data = self._get_cached_data(data_key) if data_key else self._get_most_recent_data()
            
            # Validate data before proceeding
            if data is not None:
                # Check for common data issues
                print(f"🔍 SMART AGENT: Data type: {type(data)}")
                if hasattr(data, 'shape'):
                    print(f"🔍 SMART AGENT: Current data shape: {data.shape}")
                    print(f"🔍 SMART AGENT: Data columns: {list(data.columns)[:10]}..." if hasattr(data, 'columns') and len(data.columns) > 10 else f"🔍 SMART AGENT: Data columns: {list(data.columns)}" if hasattr(data, 'columns') else "🔍 SMART AGENT: No columns attribute")
                    print(f"🔍 SMART AGENT: Data index type: {type(data.index)}")
                    # Check if data has any columns
                    if hasattr(data, 'columns') and len(data.columns) == 0:
                        print("⚠️ SMART AGENT: Data has no columns")
                        data = None
                    elif hasattr(data, 'empty') and data.empty:
                        print("⚠️ SMART AGENT: Data is empty")
                        data = None
                else:
                    print("⚠️ SMART AGENT: Data object doesn't have expected DataFrame attributes")
                    data = None
            else:
                print("🔍 SMART AGENT: No data available")
            
            self.current_data = data
            
            # If no valid data available, return early with informative message
            if data is None:
                return {
                    "success": False,
                    "error": "No valid data available for analysis",
                    "analysis_type": "smart_agent_analysis",
                    "suggestion": "Please run a filter or prediction query first to generate data for analysis"
                }
            
            # Available tools for the agent
            # Create bound tools that use this instance
            # Available tools for the agent
            # Create bound tools that use this instance
            analysis_tools = [
                self._create_summary_stats_tool(),
                self._create_correlation_tool(),
                self._create_outlier_detection_tool(),
                self._create_energy_savings_tool(),
                self._create_yearly_change_tool(),
                self._create_ranking_tool()
            ]
            
            # Extract available years from data columns
            import re
            available_years = set()
            if data is not None:
                try:
                    print(f"🔍 SMART AGENT: Processing columns for year extraction...")
                    for col in data.columns:
                        # Look for years like 20xx in column names
                        matches = re.findall(r'(20\d{2})', str(col))
                        for match in matches:
                            available_years.add(int(match))
                    print(f"🔍 SMART AGENT: Successfully extracted years: {available_years}")
                except Exception as e:
                    print(f"🚨 SMART AGENT: Error extracting years: {e}")
                    available_years = set()
            
            sorted_years = sorted(list(available_years))
            years_str = ", ".join(map(str, sorted_years)) if sorted_years else "None detected (use all available data)"
            
            print(f"🔍 SMART AGENT: Detected available years: {years_str}")
            
            # Detect available scenarios
            available_scenarios = []
            if data is not None and 'scenario' in data.columns:
                try:
                    print(f"🔍 SMART AGENT: Processing scenarios...")
                    available_scenarios = data['scenario'].unique().tolist()
                    print(f"🔍 SMART AGENT: Successfully extracted scenarios: {available_scenarios}")
                except Exception as e:
                    print(f"🚨 SMART AGENT: Error extracting scenarios: {e}")
                    available_scenarios = []
            
            scenarios_str = ", ".join([f"'{s}'" for s in available_scenarios]) if available_scenarios else "None (no scenario column)"
            print(f"🔍 SMART AGENT: Detected available scenarios: {scenarios_str}")
            
            # Inject available years and scenarios into system prompt
            system_prompt_with_context = self.SMART_AGENT_SYSTEM_PROMPT + f"\n\n**DETECTED DATA CONTEXT**:\n- **AVAILABLE YEARS**: {years_str}\n- **AVAILABLE SCENARIOS**: {scenarios_str}\n- **ALL COLUMNS**: {', '.join(list(data.columns)) if data is not None else 'None'}"

            # Create the agent using langgraph
            # Note: system_prompt_with_context is already defined above
            from langchain_core.messages import HumanMessage, ToolMessage, SystemMessage
            
            try:
                print(f"🔍 SMART AGENT: Creating agent...")
                # Use agent-compatible LLM to avoid DeepSeek-R1 tool calling issues
                from llm.llm_manager import llm_manager
                agent_llm = llm_manager.get_agent_compatible_llm()
                
                # Create the agent (remove state_modifier as it may not be supported in this version)
                agent_executor = create_react_agent(agent_llm, analysis_tools)
                print(f"🔍 SMART AGENT: Agent created successfully")
                
                print(f"🔍 SMART AGENT: Invoking agent with query: {user_query}")
                result = agent_executor.invoke({
                    "messages": [
                        SystemMessage(content=system_prompt_with_context),
                        HumanMessage(content=user_query)
                    ]
                })
                print(f"🔍 SMART AGENT: Agent execution completed")
            except Exception as e:
                print(f"🚨 SMART AGENT: Error during agent creation/execution: {e}")
                raise e
            
            # Debug: Let's see the basic structure of what we get back
            print(f"📊 SMART AGENT DEBUG: Basic agent result structure:")
            print(f"📊 SMART AGENT DEBUG: Result type: {type(result)}")
            print(f"📊 SMART AGENT DEBUG: Result keys: {list(result.keys()) if isinstance(result, dict) else 'Not a dict'}")
            if isinstance(result, dict):
                for key, value in result.items():
                    print(f"📊 SMART AGENT DEBUG: Key '{key}': type={type(value)}, length={len(value) if hasattr(value, '__len__') else 'N/A'}")
            
            # Try to extract tool results from the agent execution
            tool_results = {}
            
            # Extract messages
            messages = result.get("messages", [])
            print(f"📊 SMART AGENT: Graph finished with {len(messages)} messages")
            
            # 1. First pass: Collect all tool inputs (arguments) to map IDs to filter queries
            tool_inputs = {}
            for msg in messages:
                if hasattr(msg, 'tool_calls') and msg.tool_calls:
                    for tool_call in msg.tool_calls:
                        tool_inputs[tool_call['id']] = tool_call['args']
            
            # 2. Second pass: Process ToolMessages and aggregate results
            aggregated_scenarios = {}
            has_fresh_summary = False
            
            for msg in messages:
                if isinstance(msg, ToolMessage):
                    tool_name = msg.name if hasattr(msg, 'name') else 'unknown_tool'
                    print(f"📊 SMART AGENT: Found ToolMessage from {tool_name}")
                    
                    # Try to get raw artifact if available (best for structured data)
                    content = getattr(msg, 'artifact', None)
                    if not content and hasattr(msg, 'content'):
                         content = msg.content
                         
                    if isinstance(content, str):
                        try:
                            import json
                            # Try to parse JSON content
                            if content.strip().startswith('{') and content.strip().endswith('}'):
                                content = json.loads(content)
                        except:
                            pass
                    
                    # Special handling for summary_stats aggregation for comparisons
                    if tool_name == 'summary_stats' and isinstance(content, dict):
                        # Check if this tool call had a filter_query
                        tool_call_id = msg.tool_call_id
                        filter_query = None
                        if tool_call_id in tool_inputs:
                            filter_query = tool_inputs[tool_call_id].get('filter_query')
                        
                        if 'scenarios' in content:
                            print(f"📊 SMART AGENT: Captured fresh analysis data from {tool_name} (langgraph)")
                            has_fresh_summary = True
                            
                            # If we have a filter query, use it to rename "Baseline" to something descriptive
                            if filter_query and 'Baseline' in content['scenarios']:
                                scenarios_data = content['scenarios']['Baseline']
                                # Use filter query as scenario name (e.g. "uWindow < 1.5")
                                aggregated_scenarios[filter_query] = scenarios_data
                                print(f"📊 SMART AGENT: Renamed 'Baseline' to '{filter_query}' for aggregation")
                            else:
                                # Just merge whatever scenarios are there
                                for scenario_name, scenario_data in content['scenarios'].items():
                                    aggregated_scenarios[scenario_name] = scenario_data
                                    
                        # Also capture other result types normally
                        tool_results['fresh_analysis_data'] = content
                        tool_results['fresh_tool_name'] = tool_name
                    else:
                        # For other tools, just keep latest (or handle specific aggregation if needed)
                         if isinstance(content, dict):
                             if any(k in tool_name.lower() for k in ['correlation', 'summary', 'statistics', 'covariance', 'performance', 'outlier', 'energy', 'yearly', 'rank']):
                                tool_results['fresh_analysis_data'] = content
                                tool_results['fresh_tool_name'] = tool_name
                                print(f"📊 SMART AGENT: Captured fresh analysis data from {tool_name} (langgraph)")

            # If we collected aggregated scenarios, verify and structure them as a merged result
            if has_fresh_summary and aggregated_scenarios:
                print(f"📊 SMART AGENT: Merging {len(aggregated_scenarios)} accumulated scenarios")
                
                # Create a synthetic merged result
                merged_result = {
                    "analysis_type": "scenario_aware_summary",
                    "scenarios": aggregated_scenarios,
                    "comparison": {} # Could re-run comparison logic here if needed, but UI/Explanation handles it
                }
                
                # Overwrite the 'fresh_analysis_data' with our superior merged version
                tool_results['fresh_analysis_data'] = merged_result
            
            # Fallback: Check if we have stored correlation results from previous tool calls
            if not tool_results and hasattr(self, '_last_correlation_result') and self._last_correlation_result:
                if self._last_correlation_result.get('analysis_type') == 'scenario_aware_correlation':
                    tool_results['correlation_data'] = self._last_correlation_result
                    print(f"📊 SMART AGENT: Using cached scenario correlation data with {len(self._last_correlation_result.get('scenarios_analyzed', []))} scenarios")
                else:
                    print(f"📊 SMART AGENT: Skipping cached data (not scenario-aware), will use fresh analysis results")
            
            analysis_results = {
                "success": True,
                "analysis_type": "smart_agent_analysis",
                "results": result,
                "tool_results": tool_results,
                "user_query": user_query
            }
            
            # If we have fresh analysis data, include it at the top level for easier access
            fresh_data = tool_results.get('fresh_analysis_data')
            tool_name = tool_results.get('fresh_tool_name', '')
            
            if fresh_data:
                print(f"📊 SMART AGENT: Processing fresh analysis data from {tool_name}")
                # Map tool names to analysis types for the formatter
                if 'correlation' in tool_name:
                    analysis_results['analysis_type'] = 'fresh_correlation'
                elif 'summary' in tool_name or 'stats' in tool_name:
                    analysis_results['analysis_type'] = 'fresh_summary_stats'
                elif 'covariance' in tool_name:
                    analysis_results['analysis_type'] = 'fresh_covariance'
                elif 'performance' in tool_name:
                    analysis_results['analysis_type'] = 'fresh_performance'
                elif 'outlier' in tool_name:
                    analysis_results['analysis_type'] = 'fresh_outliers'
                elif 'energy' in tool_name:
                    analysis_results['analysis_type'] = 'fresh_energy_savings'
                elif 'yearly' in tool_name:
                    analysis_results['analysis_type'] = 'fresh_yearly_change'
                elif 'rank' in tool_name:
                    analysis_results['analysis_type'] = 'fresh_ranking'
                    
                # Merge fresh data keys into top level
                for k, v in fresh_data.items():
                    if k not in analysis_results:
                        analysis_results[k] = v
                
                analysis_results['fresh_results'] = True
                print(f"📊 SMART AGENT: Enhanced result with fresh {tool_name} data at top level")
            
            if fresh_data:
                print(f"📊 SMART AGENT: Processing fresh analysis data from {tool_name}")
                
                # Handle different types of fresh analysis results
                if 'correlation' in tool_name:
                    # Fresh correlation data from both_correlation_methods
                    analysis_results.update({
                        'pearson_correlation': fresh_data.get('pearson', {}),
                        'spearman_correlation': fresh_data.get('spearman', {}),
                        'analysis_type': 'fresh_correlation',
                        'fresh_results': True
                    })
                elif 'summary' in tool_name or 'statistics' in tool_name:
                    # Fresh summary statistics data
                    # Check if this is scenario-aware data and structure it properly
                    if isinstance(fresh_data, dict) and fresh_data.get('analysis_type') == 'scenario_aware_summary':
                        analysis_results.update({
                            'scenarios': fresh_data.get('scenarios', {}),
                            'comparison': fresh_data.get('comparison', {}),
                            'analysis_type': 'fresh_summary_stats',
                            'fresh_results': True,
                            'scenario_aware': True
                        })
                    else:
                        analysis_results.update({
                            'summary_statistics': fresh_data,
                            'analysis_type': 'fresh_summary_stats',
                            'fresh_results': True
                        })
                elif 'covariance' in tool_name:
                    # Fresh covariance analysis data
                    analysis_results.update({
                        'covariance_analysis': fresh_data,
                        'analysis_type': 'fresh_covariance',
                        'fresh_results': True
                    })
                elif 'performance' in tool_name:
                    # Fresh performance analysis data
                    analysis_results.update({
                        'performance_analysis': fresh_data,
                        'analysis_type': 'fresh_performance',
                        'fresh_results': True
                    })
                else:
                    # Generic fresh analysis data
                    analysis_results.update({
                        'fresh_analysis': fresh_data,
                        'analysis_type': 'fresh_generic',
                        'fresh_results': True
                    })
                    
                print(f"📊 SMART AGENT: Enhanced result with fresh {tool_name} data at top level")
            
            # Fallback: Handle cached correlation data if no fresh data
            elif tool_results.get('correlation_data'):
                correlation_data = tool_results['correlation_data']
                analysis_results.update({
                    'scenario_results': correlation_data.get('scenario_results', {}),
                    'scenarios_analyzed': correlation_data.get('scenarios_analyzed', []),
                    'total_data_points': correlation_data.get('total_data_points', 0),
                    'features_analyzed': correlation_data.get('features_analyzed', []),
                    'target_variables': correlation_data.get('target_variables', [])
                })
                print(f"📊 SMART AGENT: Using cached scenario correlation data")
            
            return analysis_results
            
        except Exception as e:
            import traceback
            logging.error(f"Smart analysis agent error: {e}")
            logging.error(f"Traceback: {traceback.format_exc()}")
            print(f"🚨 SMART AGENT ERROR: {e}")
            print(f"🚨 SMART AGENT TRACEBACK: {traceback.format_exc()}")
            
            # Fallback to rule-based analysis selection
            return self._fallback_analysis_selection(user_query, data_key)
    
    def _fallback_analysis_selection(self, user_query: str, data_key: str = None) -> Dict[str, Any]:
     
        query_lower = user_query.lower()
        
        # Rule-based analysis selection
        if "pearson" in query_lower and "spearman" not in query_lower:
            return self.calculate_correlations(data_key=data_key, method="pearson")
        elif "spearman" in query_lower and "pearson" not in query_lower:
            return self.calculate_correlations(data_key=data_key, method="spearman")
        elif "correlation" in query_lower:
            # If correlation method not specified, default to both
            return self.calculate_correlations(data_key=data_key, method="both")
        elif any(word in query_lower for word in ["summary", "statistics", "stats", "describe"]):
            return self.calculate_summary_stats(data_key=data_key)
        elif any(word in query_lower for word in ["mlp", "model", "features", "temporal"]):
            return self.calculate_correlations(data_key=data_key)
        else:
            # Default to correlation analysis
            return self.calculate_correlations(data_key=data_key, method="both")

    def _create_ranking_tool(self):
        """Create a bound tool for ranking buildings"""
        
        @tool("rank_buildings", args_schema=RankBuildingsInput)
        def rank_buildings(target_variable: str, order: str = "ascending", top_n: int = 10, specific_scenarios: List[str] = None):
            """
            Identify and list specific buildings ranked by a variable. 
            Use this tool when the user asks to "find", "list", "identify", or "rank" buildings with the "lowest", "highest", "best", or "worst" values.
            Returns a list of building/unit IDs and their values.
            """
            if self.current_data is None:
                return "No data available for ranking."
            
            return self.rank_buildings(target_variable, order, top_n, specific_scenarios, self.current_data)
            
        return rank_buildings

    def rank_buildings(self, target_variable: str, order: str = "ascending", top_n: int = 10, 
                      specific_scenarios: List[str] = None, data: pd.DataFrame = None) -> Dict[str, Any]:
        """
        Rank buildings based on a target variable.
        """
        if data is None:
            data = self._get_most_recent_data()
            
        if data is None or data.empty:
            return {"error": "No data available for ranking"}
            
        if target_variable not in data.columns:
            return {"error": f"Column '{target_variable}' not found in data"}
            
        # Filter by scenario if requested

        if specific_scenarios and 'scenario' in data.columns:
            # Enhanced scenario filtering with partial matching
            available_scenarios = data['scenario'].unique()
            matched_scenarios = []
            
            for req in specific_scenarios:
                req_lower = req.lower()
                for s in available_scenarios:
                    s_lower = s.lower()
                    if req_lower == s_lower or req_lower in s_lower or s_lower in req_lower:
                        matched_scenarios.append(s)
            
            if matched_scenarios:
                data = data[data['scenario'].isin(matched_scenarios)]
            else:
                return {"error": f"No data found for scenarios: {specific_scenarios}. Available: {list(available_scenarios)}"}
        
        # Sort data
        ascending = order.lower() == "ascending"
        sorted_data = data.sort_values(by=target_variable, ascending=ascending)
        
        # Get top N
        top_data = sorted_data.head(top_n)
        
        results = []
        for _, row in top_data.iterrows():
            entry = {
                "value": row[target_variable],
                "scenario": row.get('scenario', 'N/A')
            }
            if 'building_id' in row:
                entry['building_id'] = row['building_id']
            if 'unit_id' in row:
                entry['unit_id'] = row['unit_id']
            if 'OBJECTID' in row:
                entry['OBJECTID'] = row['OBJECTID']
                
            results.append(entry)
            
        return {
            "ranking_type": f"{'Lowest' if ascending else 'Highest'} {top_n} {target_variable}",
            "results": results
        }
    

    