import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompts.prompt_manager import PromptManager
from tools.prediction_tool import PredictionSubgraphState, PredictionTool
from tools.filtration_tool import FiltrationTool

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Literal, Union, Any
import pandas as pd
from langgraph.graph import StateGraph, END
import re
import time
import json
import html
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dotenv import load_dotenv 
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import tool
import numpy as np

load_dotenv()

# ===== ENHANCED THEME CONFIGURATION =====

# Beautiful gradient color palette with more colors for time series
THEME_COLORS = {
    "primary_gradient": [
        "#FF8E53",  # Primary Orange
        "#FFB88C",  # Light Orange  
        "#FFD4B3",  # Very Light Orange
        "#FFF8DC",  # Light Yellow
        "#E6F7FF",  # Very Light Teal
        "#B3E5FC",  # Light Teal
        "#4ECDC4",  # Primary Teal
        "#26A69A",  # Medium Teal
        "#66BB6A",  # Tealish Green
        "#FF7043",  # Orangish Red
        "#FFEB3B",  # Bright Yellow
        "#1DE9B6",  # Accent Teal
    ],
    "scenario_colors": {
        'Baseline': '#FF8E53',           # Primary Orange
        'Modified': '#4ECDC4',           # Primary Teal
        'Modified 1': '#4ECDC4',         # Primary Teal
        'Modified 2': '#FFEB3B',         # Light Yellow
        'Modified 3': '#66BB6A',         # Tealish Green
        'Modified 4': '#FF7043',         # Orangish Red
        'Current Data': '#FFD93D',       # Accent Yellow
        'Original': '#FFB88C',           # Light Orange
    },
    "time_series_colors": [
        "#FF6B6B",  # 2020 - Red
        "#FF8E53",  # 2025 - Orange-red
        "#FFB88C",  # 2030 - Peach
        "#FFD93D",  # 2035 - Yellow
        "#96CEB4",  # 2040 - Light green
        "#7FCDCD",  # 2045 - Light teal
        "#4ECDC4",  # 2050 - Teal
        "#41B6C4",  # 2055 - Medium teal
        "#2C7FB8",  # 2060 - Blue
        "#45B7D1",  # 2065 - Light blue
        "#253494",  # 2070 - Dark blue
        "#6A4C93",  # 2075 - Purple
        "#9B59B6",  # 2080 - Light purple
    ],
    "background": "#FAFBFC",
    "text_primary": "#2C3E50",
    "text_secondary": "#7F8C8D",
    "grid_color": "#E8EAED",
    "highlight_color": "#FF6B6B"
}

def get_theme_config():
    """Returns consistent theme configuration for all plots"""
    return {
        "layout": {
            "plot_bgcolor": THEME_COLORS["background"],
            "paper_bgcolor": THEME_COLORS["background"],
            "font": {
                "family": "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
                "size": 12,
                "color": THEME_COLORS["text_primary"]
            },
            "title": {
                "font": {"size": 18, "color": THEME_COLORS["text_primary"]},
                "x": 0.5,
                "xanchor": "center"
            },
            "xaxis": {
                "gridcolor": THEME_COLORS["grid_color"],
                "linecolor": THEME_COLORS["grid_color"],
                "tickcolor": THEME_COLORS["text_secondary"],
                "title": {"font": {"color": THEME_COLORS["text_secondary"]}}
            },
            "yaxis": {
                "gridcolor": THEME_COLORS["grid_color"], 
                "linecolor": THEME_COLORS["grid_color"],
                "tickcolor": THEME_COLORS["text_secondary"],
                "title": {"font": {"color": THEME_COLORS["text_secondary"]}}
            },
            "legend": {
                "bgcolor": "rgba(255,255,255,0.8)",
                "bordercolor": THEME_COLORS["grid_color"],
                "borderwidth": 1
            }
        },
        "color_sequence": THEME_COLORS["primary_gradient"]
    }

@dataclass
class VisualizationSubgraphState:
    task: str
    parsed_task: Optional[dict] = None
    sql_data: Optional[pd.DataFrame] = None
    prediction_state: Optional[PredictionSubgraphState] = None
    dataframe: Optional[pd.DataFrame] = None
    column_types: Optional[dict] = None
    parsed_plans: list[dict] = field(default_factory=list)
    plotly_code: Optional[str] = None
    error_info: Optional[str] = None
    chart_title: Optional[str] = None
    highlight_info: Optional[dict] = None
    fig: Optional[Any] = None
    clean_prediction_query: Optional[str] = None
    clean_filtration_query: Optional[str] = None
    use_cached_data: bool = False
    conversation_history: list = field(default_factory=list)

# ===== DATA TRANSFORMATION TOOLS =====

@tool
def wide_to_long_time_series(df: pd.DataFrame, target_metric: str = "heating", years: List[int] = None) -> pd.DataFrame:
    """
    Convert wide format time series data (2020_heat, 2025_heat, etc.) to long format (year, heating).
    
    Args:
        df: DataFrame with columns like 2020_heat, 2025_heat, 2030_heat, etc.
        target_metric: The metric to extract ('heating' or 'iod')
        years: List of years to include, defaults to 2020-2080 in 5-year intervals
        
    Returns:
        DataFrame with columns: year, value, and any other non-time columns
    """
    if years is None:
        years = list(range(2020, 2085, 5))  # 2020, 2025, 2030, ..., 2080
    
    # Find columns matching the target metric and years
    metric_key = "heat" if target_metric.lower() in ["heating", "heat", "qheat"] else "iod"
    time_columns = []
    
    for year in years:
        for col in df.columns:
            if f"{year}_{metric_key}" in col.lower():
                time_columns.append(col)
                break
    
    if not time_columns:
        print(f"⚠️ No time series columns found for metric '{target_metric}'")
        return df
    
    # Get non-time columns to preserve
    preserve_columns = [col for col in df.columns if col not in time_columns]
    
    # Create long format data
    long_data = []
    for idx, row in df.iterrows():
        base_row = {col: row[col] for col in preserve_columns}
        
        for col in time_columns:
            # Extract year from column name
            year_match = None
            for year in years:
                if str(year) in col:
                    year_match = year
                    break
            
            if year_match and pd.notna(row[col]):
                long_row = base_row.copy()
                long_row['year'] = year_match
                long_row['value'] = row[col]
                long_row['metric'] = target_metric
                long_data.append(long_row)
    
    result_df = pd.DataFrame(long_data)
    print(f"✅ Converted wide to long: {df.shape} → {result_df.shape}")
    return result_df

@tool  
def interpolate_time_series_linear(df: pd.DataFrame, method: str = "linear") -> pd.DataFrame:
    """
    Add linear interpolation between 5-year intervals for smooth time series visualization.
    
    Args:
        df: DataFrame in long format with 'year' and 'value' columns
        method: Interpolation method ('linear' supported)
        
    Returns:
        DataFrame with interpolated values between 5-year intervals
    """
    if 'year' not in df.columns or 'value' not in df.columns:
        print("⚠️ DataFrame missing 'year' or 'value' columns for interpolation")
        return df
    
    # Group by non-year/value columns to interpolate each series separately
    group_columns = [col for col in df.columns if col not in ['year', 'value']]
    
    if not group_columns:
        # Simple case - single series
        return _interpolate_single_series(df)
    
    # Complex case - multiple series (scenarios, buildings, etc.)
    interpolated_data = []
    for group_values, group_df in df.groupby(group_columns):
        interpolated_group = _interpolate_single_series(group_df)
        interpolated_data.append(interpolated_group)
    
    result_df = pd.concat(interpolated_data, ignore_index=True)
    print(f"✅ Added linear interpolation: {df.shape} → {result_df.shape}")
    return result_df

def _interpolate_single_series(series_df: pd.DataFrame) -> pd.DataFrame:
    """Helper function to interpolate a single time series"""
    # Sort by year
    series_df = series_df.sort_values('year').copy()
    
    # Get year range
    min_year = series_df['year'].min()
    max_year = series_df['year'].max()
    
    # Create full year range (annual interpolation between 5-year intervals)
    all_years = list(range(min_year, max_year + 1))
    
    # Get non-year/value columns for preservation
    preserve_columns = [col for col in series_df.columns if col not in ['year', 'value']]
    base_values = series_df.iloc[0][preserve_columns].to_dict() if preserve_columns else {}
    
    # Create interpolated data
    interpolated_rows = []
    
    for year in all_years:
        # Check if we have actual data for this year
        actual_data = series_df[series_df['year'] == year]
        
        if not actual_data.empty:
            # Use actual data
            interpolated_rows.append(actual_data.iloc[0].to_dict())
        else:
            # Interpolate between nearest years
            before_data = series_df[series_df['year'] < year]
            after_data = series_df[series_df['year'] > year]
            
            if not before_data.empty and not after_data.empty:
                before_year = before_data['year'].max()
                after_year = after_data['year'].min()
                before_value = before_data[before_data['year'] == before_year]['value'].iloc[0]
                after_value = after_data[after_data['year'] == after_year]['value'].iloc[0]
                
                # Linear interpolation
                ratio = (year - before_year) / (after_year - before_year)
                interpolated_value = before_value + ratio * (after_value - before_value)
                
                # Create interpolated row
                row = base_values.copy()
                row['year'] = year
                row['value'] = interpolated_value
                interpolated_rows.append(row)
    
    return pd.DataFrame(interpolated_rows)

@tool
def aggregate_district_data_tool(df: pd.DataFrame, aggregation_level: str = "district_mean") -> pd.DataFrame:
    """
    Properly aggregate building data to district level for visualization.
    
    Args:
        df: DataFrame with building-level data
        aggregation_level: Type of aggregation ('district_mean', 'building_mean', 'total')
        
    Returns:
        Aggregated DataFrame suitable for district-level visualization
    """
    # Check for pre-aggregated data (columns starting with 'total_')
    pre_aggregated_cols = [col for col in df.columns if col.startswith('total_')]
    if pre_aggregated_cols:
        print(f"✅ Data is already aggregated (found {len(pre_aggregated_cols)} 'total_' columns)")
        
        # Rename columns to match wide_to_long expectations (e.g., total_heating_2020 -> 2020_heat)
        rename_map = {}
        for col in pre_aggregated_cols:
            # Handle total_heating_2020 -> 2020_heat
            if 'heating' in col or 'heat' in col:
                year_match = re.search(r'(\d{4})', col)
                if year_match:
                    year = year_match.group(1)
                    rename_map[col] = f"{year}_heat"
            # Handle total_iod_2020 -> 2020_iod
            elif 'iod' in col:
                year_match = re.search(r'(\d{4})', col)
                if year_match:
                    year = year_match.group(1)
                    rename_map[col] = f"{year}_iod"
            # Fallback: just remove total_ prefix
            else:
                rename_map[col] = col.replace('total_', '')
                
        df_renamed = df.rename(columns=rename_map)
        print(f"✅ Renamed columns: {list(rename_map.keys())[:3]}... -> {list(rename_map.values())[:3]}...")
        return df_renamed

    if aggregation_level == "district_mean":
        # Group by district-related columns and take mean
        group_columns = []
        
        # Find district identifier columns
        for col in df.columns:
            if any(keyword in col.lower() for keyword in ['district', 'zone', 'area', 'region']):
                if df[col].dtype == 'object' or df[col].nunique() < len(df) * 0.8:
                    group_columns.append(col)
        
        # Also group by scenario and year for time series
        if 'scenario' in df.columns:
            group_columns.append('scenario')
        if 'year' in df.columns:
            group_columns.append('year')
        
        # If no natural group columns found, default to scenario and year
        if not group_columns:
            if 'scenario' in df.columns:
                group_columns.append('scenario')
            if 'year' in df.columns:
                group_columns.append('year')
        
        if group_columns:
            # Get numeric columns for aggregation
            numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
            
            # Aggregate
            agg_df = df.groupby(group_columns)[numeric_columns].mean().reset_index()
            print(f"✅ District aggregation: {df.shape} → {agg_df.shape}")
            return agg_df
    
    # Fallback - return original data
    print(f"⚠️ No district aggregation applied, returning original data")
    return df

@tool
def format_cached_data_for_visualization(cached_data: Any, viz_requirements: Dict[str, Any]) -> pd.DataFrame:
    """
    Ensure cached data is in proper format for visualization requirements.
    
    Args:
        cached_data: Data from cache (DataFrame, dict, or other format)
        viz_requirements: Dictionary with requirements like {'format': 'long', 'metric': 'heating'}
        
    Returns:
        Properly formatted DataFrame ready for visualization
    """
    # Convert to DataFrame if needed
    if isinstance(cached_data, dict):
        if 'data' in cached_data and isinstance(cached_data['data'], pd.DataFrame):
            df = cached_data['data']
        elif 'raw_result' in cached_data:
            raw = cached_data['raw_result']
            if isinstance(raw, pd.DataFrame):
                df = raw
            elif isinstance(raw, dict) and 'combined_df' in raw:
                df = raw['combined_df']
            else:
                df = pd.DataFrame(raw) if raw else pd.DataFrame()
        else:
            df = pd.DataFrame(cached_data)
    elif isinstance(cached_data, pd.DataFrame):
        df = cached_data.copy()
    else:
        df = pd.DataFrame()
    
    if df.empty:
        print("⚠️ No data available for formatting")
        return df
    
    # Apply requirements-based formatting
    format_type = viz_requirements.get('format', 'wide')
    target_metric = viz_requirements.get('metric', 'heating')
    
    if format_type == 'long' and any(col for col in df.columns if '_' in col and any(year in col for year in ['2020', '2025', '2030', '2040', '2050', '2060', '2070', '2080'])):
        # Convert wide to long format
        df = wide_to_long_time_series.invoke({'df': df, 'target_metric': target_metric})
    
    print(f"✅ Formatted cached data: {target_metric} in {format_type} format")
    return df

class VisualizationTool:
    def __init__(self, prediction_tool: PredictionTool, filtration_tool: FiltrationTool, 
                 llm: BaseChatModel):
        self.model = llm
        self.visualization_graph = self._build_graph()
        self.prediction_tool = prediction_tool
        self.filtration_tool = filtration_tool
        # Will be set by orchestrator for cached data access
        self.orchestrator = None

    def _parse_visualization_task(self, state: VisualizationSubgraphState) -> dict:
        """Enhanced parsing with better year context handling"""
        
        user_query = state.task
        print(f"🎨 VIZ DEBUG: Original query: {user_query}")
        
        # Extract ALL years mentioned in query (not just first one)
        mentioned_years = []
        all_years = ['2020', '2025', '2030', '2035', '2040', '2045', '2050', '2055', '2060', '2065', '2070', '2075', '2080']
        
        # CRITICAL FIX: Handle "all years" requests first
        if any(phrase in user_query.lower() for phrase in ['all years', 'all year', 'every year', 'across years']):
            mentioned_years = [int(year) for year in all_years]  # All 13 years
            print(f"🎨 VIZ PARSE DEBUG: Detected 'all years' request - using all {len(mentioned_years)} years")
        else:
            # Look for specific year mentions
            for year in all_years:
                if year in user_query:
                    mentioned_years.append(int(year))
        
        # For backward compatibility, set year_context to the first found year
        year_context = mentioned_years[0] if mentioned_years else None
        
        # Determine if this is a multi-year request
        is_multi_year_request = len(mentioned_years) > 1
        
        # Convert year_context to safe string
        year_context_str = str(year_context) if year_context else "2020"
        year_context_or_2020 = year_context if year_context else 2020
        
        enhanced_parse_prompt = PromptManager.PARSE_VISUALIZATION.format(
            task=user_query,
            year_context_str=year_context_str,
            year_context=year_context_str,
            year_context_or_2020=year_context_or_2020,
            is_multi_year_request=is_multi_year_request,
            mentioned_years=mentioned_years if mentioned_years else [2020]
        )

        try:
            messages = [
                {"role": "system", "content": enhanced_parse_prompt},
                {"role": "user", "content": user_query}
            ]

            response = self.model.invoke(messages)
            json_text = response.content.strip()
            print(f"🎨 VIZ PARSE DEBUG: LLM raw response: {json_text}")

            # Clean JSON
            if json_text.startswith("```json"):
                json_text = json_text[7:].strip()
            if json_text.endswith("```"):
                json_text = json_text[:-3].strip()

            try:
                parsed = json.loads(json_text)
                
                # CRITICAL: Handle multi-year requests properly
                if mentioned_years:
                    # Check if this is a time series request
                    is_time_series = (
                        parsed.get("graph_type") == "line" and 
                        parsed.get("x_axis") == "year"
                    ) or (
                        "time series" in user_query.lower() or
                        "over time" in user_query.lower() or
                        ("line chart" in user_query.lower() and "year" in user_query.lower())
                    )
                    
                    if is_multi_year_request and not is_time_series:
                        # Multi-year scatter/bar plot - use year as color differentiation
                        parsed["years"] = mentioned_years
                        parsed["color_by"] = "year"
                        # Use generic target names, not year-specific
                        if "heating" in parsed.get("targets", []):
                            parsed["y_axis"] = "heating"
                        elif "IOD" in parsed.get("targets", []):
                            parsed["x_axis"] = "IOD" if parsed.get("graph_type") == "scatter" else "IOD"
                        print(f"🎨 VIZ PARSE DEBUG: Multi-year request detected: {mentioned_years}")
                    elif not is_multi_year_request and not is_time_series:
                        # Single year request - apply year-specific naming
                        parsed["years"] = [year_context]
                        if "heating" in parsed.get("targets", []):
                            parsed["y_axis"] = f"{year_context}_heat"
                        elif "IOD" in parsed.get("targets", []):
                            parsed["y_axis"] = f"{year_context}_iod"
                        print(f"🎨 VIZ PARSE DEBUG: Single year context applied: {year_context}")
                    else:
                        # Time series - keep as parsed
                        print(f"🎨 VIZ PARSE DEBUG: Time series request, keeping parsed years: {parsed.get('years', [])}")
                        print(f"🎨 VIZ PARSE DEBUG: Keeping original parsed config: {parsed}")
                
                print(f"🎨 VIZ PARSE DEBUG: Successfully parsed JSON: {parsed}")

            except json.JSONDecodeError as je:
                print(f"❌ VIZ PARSE DEBUG: JSON decode failed: {je}")
                
                # Enhanced fallback with year context and scenario detection
                use_cached_data = any(word in user_query.lower() for word in ["these", "them", "this data", "results", "for these"])
                
                # Detect scenario comparison in fallback
                query_lower = user_query.lower()
                compare_scenarios = (
                    ("baseline" in query_lower and "modified" in query_lower) or
                    ("both" in query_lower and any(word in query_lower for word in ["baseline", "modified", "scenario", "retrofit"])) or
                    ("baseline vs modified" in query_lower) or
                    ("compare scenarios" in query_lower)
                )
                
                if compare_scenarios:
                    use_cached_data = True  # Force cached data for scenario comparisons
                
                # Smart aggregation and axis assignment
                years_list = [year_context] if year_context else [2020]
                smart_aggregation = "none" if len(years_list) == 1 else "building_mean"
                
                # Avoid redundant axis assignments for scatter plots
                if compare_scenarios and use_cached_data:
                    x_axis_choice = f"{year_context_str}_iod" if year_context else "2020_iod"
                    color_by_choice = "scenario"
                    targets_list = ["heating", "IOD"]
                else:
                    x_axis_choice = "scenario" if use_cached_data else "building_id"
                    color_by_choice = "scenario" if use_cached_data else "none"
                    targets_list = ["heating"]
                
                parsed = {
                    "graph_type": "scatter" if compare_scenarios else "bar",
                    "plot_title": f"{year_context_or_2020} Baseline vs Modified Comparison" if compare_scenarios else f"{year_context_or_2020} Heating Demand" if year_context else "Data Visualization",
                    "use_prediction": False,
                    "use_cached_data": use_cached_data,
                    "compare_scenarios": compare_scenarios,
                    "aggregation_mode": smart_aggregation,
                    "highlight_entity": None,
                    "targets": targets_list,
                    "years": years_list,
                    "x_axis": x_axis_choice,
                    "y_axis": f"{year_context_str}_heat" if year_context else "2020_heat",
                    "color_by": color_by_choice,
                    "clean_data_query": f"get {year_context_or_2020} heating data" if year_context else "get building data for visualization"
                }
                
                print(f"🎨 VIZ PARSE DEBUG: Using enhanced fallback with year context: {parsed}")
            
        except Exception as e:
            print(f"❌ VIZ PARSE DEBUG: Exception in parsing: {e}")
            # Emergency fallback
            parsed = {
                "graph_type": "bar",
                "plot_title": "Data Visualization",
                "use_prediction": False,
                "use_cached_data": False,
                "aggregation_mode": "building_mean",
                "compare_scenarios": False,
                "highlight_entity": None,
                "targets": ["heating"],
                "years": [2020],
                "x_axis": "building_id",
                "y_axis": "2020_heat",
                "color_by": "none",
                "clean_data_query": "Get building data for visualization"
            }
            print(f"🎨 VIZ PARSE DEBUG: Using emergency fallback: {parsed}")

        # CRITICAL FIX: Preserve original use_cached_data from orchestrator
        original_use_cached_data = state.use_cached_data
        parsed_use_cached_data = parsed.get("use_cached_data", False)
        
        # Logic: In multi-step workflows (filter -> predict -> visualize), the orchestrator
        # explicitly sets use_cached_data=True to pass data between steps.
        # We should TRUST this flag instead of requiring keyword matching.
        # CRITICAL: Check if orchestrator provided an EXPLICIT value (including False)
        if original_use_cached_data is not None:
            # Orchestrator explicitly set use_cached_data (either True or False)
            final_use_cached_data = original_use_cached_data
            if original_use_cached_data:
                print(f"🎨 VIZ PARSE DEBUG: Orchestrator explicitly set use_cached_data=True (multi-step workflow)")
            else:
                print(f"🎨 VIZ PARSE DEBUG: Orchestrator explicitly set use_cached_data=False (fresh data fetch)")
        elif "use_cached_data" in parsed:
            # No orchestrator hint, use LLM's decision
            final_use_cached_data = parsed["use_cached_data"]
            print(f"🎨 VIZ PARSE DEBUG: Using LLM decision for use_cached_data: {final_use_cached_data}")
        else:
            # Fallback to False if neither orchestrator nor LLM specified
            final_use_cached_data = False
            print(f"🎨 VIZ PARSE DEBUG: No cached data hint from orchestrator or LLM, defaulting to False")
        
        # CRITICAL FIX: If using cached data, override use_prediction to False 
        # BUT preserve aggregation mode unless user specifically requests zone-level data
        if final_use_cached_data:
            original_aggregation_mode = parsed.get("aggregation_mode", "none")
            parsed["use_prediction"] = False
            parsed["use_cached_data"] = True
            # Only force "none" if user specifically asked for zones, otherwise preserve original aggregation
            zone_keywords = ["zones", "zone", "zone-level", "unit-level", "unit level", "in zones", "individual zones"]
            user_query_lower = user_query.lower()
            if any(keyword in user_query_lower for keyword in zone_keywords):
                parsed["aggregation_mode"] = "none"  # User specifically wants zone-level data
                print(f"🎨 VIZ PARSE DEBUG: Overriding aggregation_mode to 'none' because user requested zone-level data")
            else:
                # Preserve original aggregation mode for district/building aggregation
                print(f"🎨 VIZ PARSE DEBUG: Preserving aggregation_mode '{original_aggregation_mode}' with cached data")
            print(f"🎨 VIZ PARSE DEBUG: Overriding use_prediction to False because use_cached_data is True")
        
        print(f"🎨 VIZ PARSE DEBUG: Original use_cached_data: {original_use_cached_data}")
        print(f"🎨 VIZ PARSE DEBUG: Parsed use_cached_data: {parsed_use_cached_data}")
        print(f"🎨 VIZ PARSE DEBUG: Final use_cached_data: {final_use_cached_data}")
        
        # CRITICAL: Override aggregation mode if user explicitly requests zones/unit-level data (but only if not using cached data)
        if not final_use_cached_data:
            zone_keywords = ["zones", "zone", "zone-level", "unit-level", "unit level", "in zones", "individual zones"]
            building_keywords = ["buildings", "building-level", "building level", "per building"]
            
            user_query_lower = user_query.lower()
            # 🚨 PRIORITY: Zone keywords take precedence over building keywords
            if any(keyword in user_query_lower for keyword in zone_keywords):
                parsed["aggregation_mode"] = "none"  # Show individual zones/units
                print(f"🎨 VIZ PARSE DEBUG: Detected zone keywords ({[k for k in zone_keywords if k in user_query_lower]}), overriding aggregation_mode to 'none'")
            elif any(keyword in user_query_lower for keyword in building_keywords):
                # Only apply building aggregation if NO zone keywords are present
                parsed["aggregation_mode"] = "building_mean"  # Building-level aggregation
                print(f"🎨 VIZ PARSE DEBUG: Detected building keywords, setting aggregation_mode to 'building_mean'")
        
        return {
            "parsed_task": parsed,
            "chart_title": parsed.get("plot_title", "Data Visualization"),
            "use_cached_data": final_use_cached_data
        }

    def _convert_analysis_to_visualization_data(self, analysis_results: dict, task: dict, user_query: str) -> dict:
        """Convert analysis results (correlations, etc.) to DataFrame for visualization using DataMapper"""
        if hasattr(self, 'orchestrator') and hasattr(self.orchestrator, 'data_mapper'):
            print(f"🎨 ANALYSIS CONVERT: Delegating to DataMapper")
            return self.orchestrator.data_mapper.convert_analysis_to_viz(analysis_results)
        
        print(f"🎨 ANALYSIS CONVERT: DataMapper not available, returning empty")
        return {"sql_data": pd.DataFrame()}

    def _get_prediction_data(self, state: VisualizationSubgraphState) -> dict:
        """Enhanced data retrieval using DataMapper"""
        task = state.parsed_task
        use_cached_data = task.get('use_cached_data', False) or state.use_cached_data
        
        print(f"🎨 VIZ DEBUG: _get_prediction_data called")
        
        if use_cached_data and self.orchestrator and hasattr(self.orchestrator, 'data_mapper'):
            print(f"🎨 VIZ DEBUG: Delegating to DataMapper for visualization data")
            return self.orchestrator.data_mapper.get_data_for_visualization(state.task)
            
        print(f"🎨 VIZ DEBUG: DataMapper not available or use_cached_data=False - proceeding to fresh fetch")
        # return {"sql_data": None}  <-- REMOVED: This was preventing fresh data fetching
                    

        
        # Special handling for baseline vs modified requests when cached data not found
        compare_scenarios = task.get("compare_scenarios", False) if task else False
        if compare_scenarios and use_cached_data:
            print("🎨 VIZ DEBUG: Baseline vs modified requested but cached data not found in expected format")
            print("🎨 VIZ DEBUG: This might indicate the user wants to compare scenarios from previous prediction")
            print("🎨 VIZ DEBUG: Falling back to creating new prediction for comparison")
            
            # FIXED: Instead of throwing error, fall back to creating new prediction
            # Force use_prediction to True and continue with prediction flow
            task['use_prediction'] = True
        
        # Original logic if not using cached data or cached data not available
        if not task or not task.get("use_prediction"):
            try:
                clean_query = task.get("clean_data_query") or "filter building data"                
                print(f"🎨 VIZ DEBUG: Using filtration with clean query: {clean_query}")
                filtration_result = self.filtration_tool.run(clean_query)
                
                # CRITICAL FIX: Extract DataFrame from filter tool's dict result
                # Filter tool returns {'data': DataFrame, 'sql': str, 'metadata': dict, ...}
                if isinstance(filtration_result, dict):
                    if 'data' in filtration_result and isinstance(filtration_result['data'], pd.DataFrame):
                        print(f"🎨 VIZ DEBUG: Extracted DataFrame from filtration result, shape: {filtration_result['data'].shape}")
                        return {"sql_data": filtration_result['data']}
                    elif 'error' in filtration_result:
                        return {"error_info": filtration_result.get('error', 'Unknown filtration error')}
                    else:
                        print(f"🎨 VIZ DEBUG: Unexpected filtration result structure: {filtration_result.keys()}")
                        return {"error_info": "Filtration returned unexpected format"}
                elif isinstance(filtration_result, pd.DataFrame):
                    # Legacy support: if filter tool returns DataFrame directly
                    return {"sql_data": filtration_result}
                else:
                    return {"error_info": f"Filtration returned unexpected type: {type(filtration_result)}"}
            except Exception as e:
                return {"error_info": f"Filtration failed: {e}"}
        else:
            try:
                clean_query = task.get("clean_data_query") or "predict building energy data"
                print(f"🔮 Using prediction with clean query: {clean_query}")
                pred_state = PredictionSubgraphState(query=clean_query)
                prediction_result = self.prediction_tool.prediction_graph.invoke(pred_state)
                prediction_state = PredictionSubgraphState(**prediction_result)
                return {"prediction_state": prediction_state}
            except Exception as e:
                try:
                    clean_query = "filter building data"
                    print(f"⚠️ Prediction failed, using filtration with clean query: {clean_query}")
                    filtration_result = self.filtration_tool.run(clean_query)
                    
                    # CRITICAL FIX: Extract DataFrame from filter tool's dict result (same as above)
                    if isinstance(filtration_result, dict) and 'data' in filtration_result:
                        return {"sql_data": filtration_result['data']}
                    elif isinstance(filtration_result, pd.DataFrame):
                        return {"sql_data": filtration_result}
                    else:
                        return {"error_info": f"Filtration fallback returned unexpected type: {type(filtration_result)}"}
                except Exception as e2:
                    return {"error_info": f"Both prediction and filtration failed: {e2}"}

    def _apply_smart_filtering(self, df: pd.DataFrame, task: dict, user_query: str) -> pd.DataFrame:
        """
        Intelligently filter cached prediction data based on user's specific request.
        
        Args:
            df: Combined DataFrame with all cached prediction data
            task: Parsed task information
            user_query: Original user query for context
        
        Returns:
            Filtered DataFrame matching user's specific request
        """
        print(f"🎨 SMART FILTER DEBUG: Original query: {user_query}")
        print(f"🎨 SMART FILTER DEBUG: Input DF shape: {df.shape}")
        print(f"🎨 SMART FILTER DEBUG: Available columns: {list(df.columns)}")
        
        filtered_df = df.copy()
        
        # 1. YEAR FILTERING: Extract specific years mentioned in query
        specific_years = []
        year_keywords = ['2020', '2025', '2030', '2035', '2040', '2045', '2050', '2055', '2060', '2065', '2070', '2075', '2080']
        
        # Check for "all years" keyword first
        if any(phrase in user_query.lower() for phrase in ['all years', 'all year', 'every year', 'across years']):
            print(f"🎨 YEAR DEBUG: Detected 'all years' request - using full range")
            specific_years = [int(year) for year in year_keywords]  # All 13 years
        else:
            # Look for specific year mentions
            for year in year_keywords:
                if year in user_query:
                    specific_years.append(int(year))
        
        # Also check task-parsed years
        task_years = task.get('years', []) if task else []
        if task_years:
            specific_years.extend(task_years)
        
        specific_years = list(set(specific_years))  # Remove duplicates
        
        if specific_years:
            print(f"🎨 SMART FILTER DEBUG: Filtering to specific years: {specific_years}")
            
            # Filter columns to only include requested years
            year_cols = []
            other_cols = []
            
            for col in filtered_df.columns:
                is_year_col = False
                for year in specific_years:
                    if str(year) in col and ('heat' in col or 'iod' in col):
                        year_cols.append(col)
                        is_year_col = True
                        break
                
                if not is_year_col and col not in ['scenario', 'data_source', 'building_id', 'unit_id']:
                    # Keep non-year columns that aren't data columns
                    other_cols.append(col)
                elif col in ['scenario', 'data_source', 'building_id', 'unit_id']:
                    # Always keep these essential columns
                    other_cols.append(col)
            
            # Keep only relevant columns
            keep_cols = year_cols + other_cols
            if keep_cols:
                filtered_df = filtered_df[keep_cols]
                print(f"🎨 SMART FILTER DEBUG: After year filtering, columns: {list(filtered_df.columns)}")
        
        # 2. EXACT COMBINATION FILTERING: Parse specific year-metric combinations
        specific_combinations = self._parse_year_metric_combinations(user_query)
        print(f"🎨 SMART FILTER DEBUG: Parsed specific combinations: {specific_combinations}")
        
        if specific_combinations:
            # User specified exact year-metric pairs like "2045 heating and 2025 iod"
            target_columns = []
            for combo in specific_combinations:
                year = combo['year']
                metric = combo['metric']
                
                # Create column name based on metric type
                if metric == 'heat':
                    col_name = f"{year}_heat"
                elif metric == 'iod':
                    col_name = f"{year}_iod"
                    
                target_columns.append(col_name)
            
            print(f"🎨 SMART FILTER DEBUG: Target columns from combinations: {target_columns}")
            
            # Filter to only these specific columns
            essential_cols = ['scenario', 'data_source', 'building_id', 'unit_id']
            available_target_cols = [col for col in target_columns if col in filtered_df.columns]
            keep_cols = available_target_cols + [col for col in essential_cols if col in filtered_df.columns]
            
            if available_target_cols:
                filtered_df = filtered_df[keep_cols]
                print(f"🎨 SMART FILTER DEBUG: Filtered to specific combinations, columns: {list(filtered_df.columns)}")
            else:
                print(f"🎨 SMART FILTER DEBUG: No target columns found in data!")
                # Show what's available
                available_data = [col for col in filtered_df.columns if any(x in col.lower() for x in ['heat', 'iod'])]
                missing_cols = [col for col in target_columns if col not in filtered_df.columns]
                filtered_df['data_note'] = f"Requested: {', '.join(missing_cols)} | Available: {', '.join(available_data[:5])}"
        
        else:
            # Fallback to general filtering if no specific combinations found
            query_lower = user_query.lower()
            
            # Check what metrics are requested
            wants_iod = any(term in query_lower for term in ['iod', 'density'])
            wants_heating = any(term in query_lower for term in ['qheat', 'heat', 'heating'])
            
            # Also check parsed targets
            task_targets = task.get('targets', []) if task else []
            if 'IOD' in task_targets:
                wants_iod = True
            if 'heating' in task_targets:
                wants_heating = True
            
            print(f"🎨 SMART FILTER DEBUG: Fallback - Wants IOD: {wants_iod}, Wants heating: {wants_heating}")
            
            # If only one metric is wanted, filter columns
            if wants_iod and not wants_heating:
                # Keep only IOD columns
                iod_cols = [col for col in filtered_df.columns if 'iod' in col.lower()]
                
                # CRITICAL FIX: Filter IOD columns by specific years if requested
                if specific_years:
                    filtered_iod_cols = []
                    for col in iod_cols:
                        for year in specific_years:
                            if str(year) in col:
                                filtered_iod_cols.append(col)
                                break
                    iod_cols = filtered_iod_cols
                
                essential_cols = ['scenario', 'data_source', 'building_id', 'unit_id']
                keep_cols = iod_cols + [col for col in essential_cols if col in filtered_df.columns]
                
                if not iod_cols:
                    print(f"🎨 SMART FILTER DEBUG: User requested IOD but no IOD columns found!")
                    available_data = [col for col in filtered_df.columns if any(x in col.lower() for x in ['heat', 'iod'])]
                    print(f"🎨 SMART FILTER DEBUG: Available data columns: {available_data}")
                    
                    # Show what's available but add a clear message about the mismatch
                    filtered_df['data_note'] = f"Requested: IOD data | Available: {', '.join([col.replace('_heat', ' heating') for col in available_data if 'heat' in col][:3])}..."
                    print(f"🎨 SMART FILTER DEBUG: Added data_note column to explain mismatch")
                else:
                    filtered_df = filtered_df[keep_cols]
                    print(f"🎨 SMART FILTER DEBUG: Filtered to IOD only, columns: {list(filtered_df.columns)}")
                
            elif wants_heating and not wants_iod:
                # Keep only heating columns  
                heat_cols = [col for col in filtered_df.columns if 'heat' in col.lower()]
                
                # CRITICAL FIX: Filter heating columns by specific years if requested
                if specific_years:
                    filtered_heat_cols = []
                    for col in heat_cols:
                        for year in specific_years:
                            if str(year) in col:
                                filtered_heat_cols.append(col)
                                break
                    heat_cols = filtered_heat_cols
                
                essential_cols = ['scenario', 'data_source', 'building_id', 'unit_id']
                keep_cols = heat_cols + [col for col in essential_cols if col in filtered_df.columns]
                
                if not heat_cols:
                    print(f"🎨 SMART FILTER DEBUG: User requested heating but no heating columns found!")
                    available_data = [col for col in filtered_df.columns if any(x in col.lower() for x in ['heat', 'iod'])]
                    print(f"🎨 SMART FILTER DEBUG: Available data columns: {available_data}")
                    
                    # Show what's available but add a clear message about the mismatch
                    filtered_df['data_note'] = f"Requested: Heating data | Available: {', '.join([col.replace('_iod', ' IOD') for col in available_data if 'iod' in col][:3])}..."
                    print(f"🎨 SMART FILTER DEBUG: Added data_note column to explain mismatch")
                else:
                    filtered_df = filtered_df[keep_cols]
                    print(f"🎨 SMART FILTER DEBUG: Filtered to heating only, columns: {list(filtered_df.columns)}")
        
        # 3. BUILDING FILTERING: Filter to specific buildings if mentioned
        building_match = None
        import re
        building_pattern = r'building\s+(\d+_\d+|\d+)'
        match = re.search(building_pattern, user_query.lower())
        if match:
            building_match = match.group(1)
            print(f"🎨 SMART FILTER DEBUG: Filtering to building: {building_match}")
            
            if 'building_id' in filtered_df.columns:
                filtered_df = filtered_df[filtered_df['building_id'] == building_match]
                print(f"🎨 SMART FILTER DEBUG: After building filter: {filtered_df.shape}")
        
        print(f"🎨 SMART FILTER DEBUG: Final filtered DF shape: {filtered_df.shape}")
        print(f"🎨 SMART FILTER DEBUG: Final columns: {list(filtered_df.columns)}")
        
        return filtered_df

    def _extract_from_full_prediction_state(self, full_state, task: dict, user_query: str):
        """
        Extract requested data from the full prediction state for follow-up queries.
        This handles intermediate data retrieval after a prediction has been made.
        
        Supports:
        - Result data: IOD/heating predictions (can be table or visualization)
        - Input parameter data: uWall, uRoof, etc. (always table format)
        - Year filtering: specific years or all years
        - Scenario comparison: baseline vs modified
        """
        print(f"🎨 FULL STATE DEBUG: Extracting from full prediction state")
        print(f"🎨 FULL STATE DEBUG: User query: {user_query}")
        print(f"🎨 FULL STATE DEBUG: Full state keys: {list(full_state.keys()) if isinstance(full_state, dict) else 'Not a dict'}")
        
        # Determine what the user wants now
        query_lower = user_query.lower()
        wants_iod = any(term in query_lower for term in ['iod', 'density', 'overheating', 'discomfort'])
        wants_heating = any(term in query_lower for term in ['qheat', 'heat', 'heating', 'energy'])
        wants_input_data = any(term in query_lower for term in [
            'modified df', 'modified data', 'input param', 'parameter', 'what was modified',
            'uwall', 'uroof', 'uwindow', 'infiltration', 'shgc', 'u-value', 'u value', 
            'building param', 'thermal param', 'modification', 'changes made'
        ])
        
        # Enhanced parsing for specific year-metric combinations
        # For queries like "2045 heating and 2025 iod", extract exact pairs
        specific_combinations = self._parse_year_metric_combinations(user_query)
        
        # Fallback: if no specific combinations found, use the old logic  
        if not specific_combinations:
            specific_years = []
            year_keywords = ['2020', '2025', '2030', '2035', '2040', '2045', '2050', '2055', '2060', '2065', '2070', '2075', '2080']
            
            # Check for "all years" keyword first
            if any(phrase in user_query.lower() for phrase in ['all years', 'all year', 'every year', 'across years']):
                print(f"🎨 YEAR DEBUG: Detected 'all years' request in fallback - using full range")
                specific_years = [int(year) for year in year_keywords]  # All 13 years
            else:
                # Look for specific year mentions
                for year in year_keywords:
                    if year in user_query:
                        specific_years.append(int(year))
        else:
            # Extract years from specific combinations for backward compatibility
            specific_years = list(set(combo['year'] for combo in specific_combinations))
        
        print(f"🎨 FULL STATE DEBUG: Wants IOD: {wants_iod}, Wants heating: {wants_heating}, Wants input data: {wants_input_data}")
        print(f"🎨 FULL STATE DEBUG: Specific years: {specific_years}")
        print(f"🎨 FULL STATE DEBUG: Specific combinations: {specific_combinations}")
        
        # ✨ PRIORITY 1: Handle input parameter requests (modified_df)
        if wants_input_data:
            print(f"🎨 FULL STATE DEBUG: User wants input parameters (modified DataFrames)")
            return self._extract_input_parameters(full_state, user_query)
        
        # ✨ PRIORITY 2: Handle result data requests (IOD/heating predictions)
        if wants_iod or wants_heating:
            print(f"🎨 FULL STATE DEBUG: User wants prediction results")
            return self._extract_prediction_results(full_state, user_query, wants_iod, wants_heating, specific_years, task)
        
        # ✨ FALLBACK: Extract whatever is available
        print(f"🎨 FULL STATE DEBUG: Unclear request, extracting all available data")
        return self._extract_all_available_data(full_state, user_query, specific_years)

    def _extract_input_parameters(self, full_state, user_query):
        """Extract modified input parameters (always shown as table)"""
        print(f"🎨 INPUT PARAMS DEBUG: Extracting input parameters")
        
        # Get baseline and modified input DataFrames
        filtered_baseline_df = full_state.get('filtered_baseline_df')
        filtered_modified_dfs = full_state.get('filtered_modified_df', [])
        
        if not filtered_modified_dfs:
            print(f"🎨 INPUT PARAMS DEBUG: No modified DataFrames found")
            return {"error_info": "No modified input parameters found in prediction state"}
        
        combined_dfs = []
        
        # Add baseline parameters if available
        if filtered_baseline_df is not None and not filtered_baseline_df.empty:
            baseline_input = filtered_baseline_df.copy()
            baseline_input['scenario'] = 'Baseline'
            baseline_input['data_source'] = 'input_parameters'
            combined_dfs.append(baseline_input)
            print(f"🎨 INPUT PARAMS DEBUG: Added baseline parameters: {baseline_input.shape}")
        
        # Add modified parameters
        for i, mod_df in enumerate(filtered_modified_dfs):
            if mod_df is not None and not mod_df.empty:
                modified_input = mod_df.copy()
                modified_input['scenario'] = f'Modified {i+1}' if len(filtered_modified_dfs) > 1 else 'Modified'
                modified_input['data_source'] = 'input_parameters'
                combined_dfs.append(modified_input)
                print(f"🎨 INPUT PARAMS DEBUG: Added modified parameters {i+1}: {modified_input.shape}")
        
        if combined_dfs:
            combined_df = pd.concat(combined_dfs, ignore_index=True)
            print(f"🎨 INPUT PARAMS DEBUG: Combined parameters shape: {combined_df.shape}")
            print(f"🎨 INPUT PARAMS DEBUG: Parameters columns: {list(combined_df.columns)}")
            return {"sql_data": combined_df}
        
        return {"error_info": "No input parameter data available"}

    def _extract_prediction_results(self, full_state, user_query, wants_iod, wants_heating, specific_years, task=None):
        """Extract prediction results (IOD/heating) with proper year filtering"""
        print(f"🎨 RESULTS DEBUG: Extracting prediction results")
        print(f"🎨 RESULTS DEBUG: Wants IOD: {wants_iod}, Wants heating: {wants_heating}")
        print(f"🎨 RESULTS DEBUG: Specific years: {specific_years}")
        
        # Extract baseline prediction results
        baseline_prediction = full_state.get('baseline_prediction')
        print(f"🎨 BASELINE DEBUG: baseline_prediction type: {type(baseline_prediction)}")
        print(f"🎨 BASELINE DEBUG: baseline_prediction is None: {baseline_prediction is None}")
        
        if isinstance(baseline_prediction, dict):
            print(f"🎨 BASELINE DEBUG: baseline_prediction keys: {list(baseline_prediction.keys())}")
            from tools.prediction_tool import PredictionResults
            baseline_prediction = PredictionResults(**baseline_prediction)
            print(f"🎨 BASELINE DEBUG: Converted to PredictionResults object")
        
        # Extract modified prediction results  
        modification_results = full_state.get('modification_results', [])
        print(f"🎨 BASELINE DEBUG: Found {len(modification_results)} modification results")
        
        combined_dfs = []
        
        # Process baseline data
        if baseline_prediction:
            print(f"🎨 BASELINE DEBUG: Processing baseline prediction...")
            # Check if we need individual unit data based on task
            use_individual_units = task and task.get('aggregation_mode') == 'none'
            baseline_data = self._extract_data_from_prediction_results(
                baseline_prediction, wants_iod, wants_heating, specific_years, 'Baseline', use_individual_units
            )
            print(f"🎨 BASELINE DEBUG: baseline_data type: {type(baseline_data)}")
            print(f"🎨 BASELINE DEBUG: baseline_data is None: {baseline_data is None}")
            if hasattr(baseline_data, 'empty'):
                print(f"🎨 BASELINE DEBUG: baseline_data is empty: {baseline_data.empty}")
            if hasattr(baseline_data, 'columns'):
                print(f"🎨 BASELINE DEBUG: baseline_data columns: {list(baseline_data.columns)}")
            
            # DEBUG: Check if baseline_prediction has the data we expect
            if hasattr(baseline_prediction, 'heating_df'):
                heating_df = baseline_prediction.heating_df
                print(f"🎨 BASELINE DEBUG: baseline_prediction.heating_df shape: {heating_df.shape if hasattr(heating_df, 'shape') else 'No shape'}")
                print(f"🎨 BASELINE DEBUG: baseline_prediction.heating_df columns: {list(heating_df.columns) if hasattr(heating_df, 'columns') else 'No columns'}")
                
                # Check what year data actually exists vs what's being requested
                available_heat_years = []
                for col in heating_df.columns:
                    if 'heat' in col.lower():
                        for year in ['2020', '2025', '2030', '2035', '2040', '2045', '2050', '2055', '2060', '2065', '2070', '2075', '2080']:
                            if year in col:
                                available_heat_years.append(year)
                                
                print(f"🎨 BASELINE DEBUG: Available heating years: {available_heat_years}")
                print(f"🎨 BASELINE DEBUG: Requested years: {specific_years}")
                
                # Check if requested years are available
                missing_years = [str(year) for year in specific_years if str(year) not in available_heat_years]
                if missing_years:
                    print(f"🎨 BASELINE DEBUG: ❌ MISSING YEARS: {missing_years} not in available data")
                    # Try to get from unfiltered baseline_df if available
                    unfiltered_baseline = full_state.get('baseline_df')
                    if unfiltered_baseline is not None and hasattr(unfiltered_baseline, 'columns'):
                        print(f"🎨 BASELINE DEBUG: Checking unfiltered baseline_df with {len(unfiltered_baseline.columns)} columns")
                        print(f"🎨 BASELINE DEBUG: Unfiltered baseline columns: {list(unfiltered_baseline.columns)}")
                        # Check if the missing years exist in precomputed columns
                        missing_cols_found = []
                        for missing_year in missing_years:
                            target_col = f"{missing_year}_heat" if wants_heating else f"{missing_year}_iod"
                            if target_col in unfiltered_baseline.columns:
                                missing_cols_found.append(target_col)
                        if missing_cols_found:
                            print(f"🎨 BASELINE DEBUG: ✅ Found missing years in unfiltered data: {missing_cols_found}")
                            # Extract from unfiltered baseline
                            id_cols = ['unit_id', 'building_id', 'area']
                            extract_cols = id_cols + missing_cols_found
                            recovered_baseline = unfiltered_baseline[extract_cols].copy()
                            print(f"🎨 BASELINE DEBUG: Recovered baseline data shape: {recovered_baseline.shape}")
                            # Use recovered data instead
                            # Check if we need individual unit data based on task
                            use_individual_units = task and task.get('aggregation_mode') == 'none'
                            baseline_data = self._extract_data_from_dataframe(
                                recovered_baseline, specific_years, wants_iod, wants_heating, 'Baseline', 'prediction_results', use_individual_units
                            )
                else:
                    print(f"🎨 BASELINE DEBUG: ✅ All requested years available")
            if baseline_data is not None and not baseline_data.empty:
                combined_dfs.append(baseline_data)
                print(f"🎨 RESULTS DEBUG: Added baseline data: {baseline_data.shape}")
            else:
                print(f"🎨 BASELINE DEBUG: ❌ Baseline data is None or empty - not adding to combined_dfs")
        else:
            print(f"🎨 BASELINE DEBUG: ❌ No baseline_prediction found")
        
        # Process modified data  
        for i, mod_result in enumerate(modification_results):
            if isinstance(mod_result, dict):
                mod_prediction = mod_result.get('prediction')
            else:
                mod_prediction = getattr(mod_result, 'prediction', None)
            
            if isinstance(mod_prediction, dict):
                from tools.prediction_tool import PredictionResults
                mod_prediction = PredictionResults(**mod_prediction)
                
                scenario_name = f'Modified {i+1}' if len(modification_results) > 1 else 'Modified'
                # Check if we need individual unit data based on task
                use_individual_units = task and task.get('aggregation_mode') == 'none'
                modified_data = self._extract_data_from_prediction_results(
                    mod_prediction, wants_iod, wants_heating, specific_years, scenario_name, use_individual_units
                )
                if modified_data is not None:
                    combined_dfs.append(modified_data)
                    print(f"🎨 RESULTS DEBUG: Added modified data {i+1}: {modified_data.shape}")
        
        if combined_dfs:
            combined_df = pd.concat(combined_dfs, ignore_index=True)
            print(f"🎨 RESULTS DEBUG: Final combined results shape: {combined_df.shape}")
            print(f"🎨 RESULTS DEBUG: Final columns: {list(combined_df.columns)}")
            
            # Apply smart filtering for year and metric filtering
            task_dict = task if task else {}
            filtered_df = self._apply_smart_filtering(combined_df, task_dict, user_query)
            return {"sql_data": filtered_df}
        
        print(f"🎨 RESULTS DEBUG: No prediction results found")
        return {"error_info": "No prediction results available in full prediction state"}

    def _parse_year_metric_combinations(self, user_query: str):
        """
        Parse specific year-metric combinations from user query.
        Uses simple regex since LLM already handles metric variations.
        
        Examples:
        - "2045 heating and 2025 iod" → [{'year': 2045, 'metric': 'heat'}, {'year': 2025, 'metric': 'iod'}]
        - "2030 heat" → [{'year': 2030, 'metric': 'heat'}]
        - "all years for both IOD and heating" → all 13 years × 2 metrics = 26 combinations
        """
        import re
        
        combinations = []
        query_lower = user_query.lower()
        
        # CRITICAL FIX: Handle "all years" requests first
        if any(phrase in query_lower for phrase in ['all years', 'all year', 'every year', 'across years']):
            print(f"🎨 COMBINATION DEBUG: Detected 'all years' request - generating all combinations")
            all_years = [2020, 2025, 2030, 2035, 2040, 2045, 2050, 2055, 2060, 2065, 2070, 2075, 2080]
            
            # Check what metrics are requested
            has_heating = any(term in query_lower for term in ['heat', 'heating', 'qheat'])
            has_iod = 'iod' in query_lower
            
            # If no specific metrics mentioned, include both (common for scatter plots)
            if not has_heating and not has_iod:
                has_heating = has_iod = True
                
            # Generate all combinations
            for year in all_years:
                if has_heating:
                    combinations.append({'year': year, 'metric': 'heat'})
                if has_iod:
                    combinations.append({'year': year, 'metric': 'iod'})
            
            print(f"🎨 COMBINATION DEBUG: Generated {len(combinations)} combinations for all years")
            return combinations
        
        # Extract year-metric pairs using the patterns the LLM understands
        # Enhanced patterns to catch more variations
        heat_patterns = [
            r'(\d{4}).*?(?:heat|qheat|heating)', 
            r'(\d{4})\'?s.*?(?:heat|qheat|heating)',
            r'(?:heat|heating|qheat).*?(\d{4})'
        ]
        iod_patterns = [
            r'(\d{4}).*?iod', 
            r'(\d{4})\'?s.*?iod',
            r'iod.*?(\d{4})'
        ]
        
        # Find heating mentions
        for pattern in heat_patterns:
            matches = re.findall(pattern, query_lower)
            for year_str in matches:
                year = int(year_str)
                if 2020 <= year <= 2080:
                    combinations.append({'year': year, 'metric': 'heat'})
        
        # Find IOD mentions  
        for pattern in iod_patterns:
            matches = re.findall(pattern, query_lower)
            for year_str in matches:
                year = int(year_str)
                if 2020 <= year <= 2080:
                    combinations.append({'year': year, 'metric': 'iod'})
        
        # Remove duplicates
        unique_combinations = []
        for combo in combinations:
            if combo not in unique_combinations:
                unique_combinations.append(combo)
        
        return unique_combinations

    def _extract_all_available_data(self, full_state, user_query, specific_years):
        """Fallback: extract whatever data is available"""
        print(f"🎨 FALLBACK DEBUG: Extracting all available data")
        
        # Try to extract both input parameters and results
        input_result = self._extract_input_parameters(full_state, user_query)
        if 'sql_data' in input_result:
            return input_result
            
        results_result = self._extract_prediction_results(full_state, user_query, True, True, specific_years)
        if 'sql_data' in results_result:
            return results_result
            
        return {"error_info": "No data available in full prediction state"}

    def _extract_data_from_dataframe(self, df, specific_years, wants_iod, wants_heating, scenario_name, data_source, use_individual_units=False):
        """Extract data from raw DataFrame (used for recovered baseline data)"""
        if df is None or df.empty:
            return pd.DataFrame()
            
        data_rows = []
        
        if use_individual_units and 'unit_id' in df.columns:
            # Extract individual unit data (for zone-level analysis)
            print(f"🎨 EXTRACT DEBUG: Extracting individual unit data for {scenario_name}")
            for _, unit_row in df.iterrows():
                row = {
                    'unit_id': unit_row['unit_id'],
                    'building_id': unit_row['building_id'], 
                    'scenario': scenario_name, 
                    'data_source': data_source
                }
                
                # Extract heating data if requested
                if wants_heating:
                    for col in df.columns:
                        if 'heat' in col.lower() and col not in ['unit_id', 'building_id', 'area']:
                            if specific_years:
                                # Only include if this column matches requested years
                                col_year = None
                                for year in specific_years:
                                    if str(year) in col:
                                        col_year = year
                                        break
                                if col_year:
                                    row[col] = unit_row[col]
                            else:
                                # Include all heating columns
                                row[col] = unit_row[col]
                
                # Extract IOD data if requested
                if wants_iod:
                    for col in df.columns:
                        if 'iod' in col.lower() and col not in ['unit_id', 'building_id', 'area']:
                            if specific_years:
                                # Only include if this column matches requested years
                                col_year = None
                                for year in specific_years:
                                    if str(year) in col:
                                        col_year = year
                                        break
                                if col_year:
                                    row[col] = unit_row[col]
                            else:
                                # Include all IOD columns
                                row[col] = unit_row[col]
                
                if len(row) > 4:  # More than just unit_id, building_id, scenario, data_source
                    data_rows.append(row)
        else:
            # Building-level aggregation (existing logic)
            building_id = df['building_id'].iloc[0] if 'building_id' in df.columns else '0_0'
            
            row = {'building_id': building_id, 'scenario': scenario_name, 'data_source': data_source}
        
        # Extract heating data if requested
        if wants_heating:
            for col in df.columns:
                if 'heat' in col.lower() and col not in ['unit_id', 'building_id', 'area']:
                    if specific_years:
                        # Only include if this column matches requested years
                        col_year = None
                        for year in specific_years:
                            if str(year) in col:
                                col_year = year
                                break
                        if col_year:
                            # Use building-level aggregation (mean across units)
                            row[col] = df[col].mean() if len(df) > 0 else 0
                    else:
                        # Include all heating columns
                        row[col] = df[col].mean() if len(df) > 0 else 0
        
        # Extract IOD data if requested
        if wants_iod:
            for col in df.columns:
                if 'iod' in col.lower() and col not in ['unit_id', 'building_id', 'area']:
                    if specific_years:
                        # Only include if this column matches requested years
                        col_year = None
                        for year in specific_years:
                            if str(year) in col:
                                col_year = year
                                break
                        if col_year:
                            # Use building-level aggregation (mean across units)
                            row[col] = df[col].mean() if len(df) > 0 else 0
                    else:
                        # Include all IOD columns
                        row[col] = df[col].mean() if len(df) > 0 else 0
        
        if len(row) > 3:  # More than just building_id, scenario, data_source
            data_rows.append(row)
            print(f"🎨 EXTRACT DEBUG: Extracted {len(data_rows)} rows from DataFrame for {scenario_name}")
            return pd.DataFrame(data_rows)
        
        return pd.DataFrame()

    def _extract_data_from_prediction_results(self, prediction_obj, wants_iod, wants_heating, specific_years, scenario_name, use_individual_units=False):
        """Extract data from a PredictionResults object with proper year filtering"""
        data_rows = []
        
        # Extract heating data
        if wants_heating and hasattr(prediction_obj, 'heating_df'):
            heating_df = prediction_obj.heating_df
            if not heating_df.empty:
                if use_individual_units and 'unit_id' in heating_df.columns:
                    # Extract individual unit data
                    print(f"🎨 EXTRACT DEBUG: Extracting {len(heating_df)} individual units for {scenario_name}")
                    for _, unit_row in heating_df.iterrows():
                        row = {
                            'unit_id': unit_row['unit_id'],
                            'building_id': unit_row['building_id'], 
                            'scenario': scenario_name, 
                            'data_source': 'prediction_results'
                        }
                        
                        # Add heating columns
                        for col in heating_df.columns:
                            if 'heat' in col.lower() and col not in ['unit_id', 'building_id', 'area']:
                                if specific_years:
                                    # Only include if this column matches requested years
                                    col_year = None
                                    for year in specific_years:
                                        if str(year) in col:
                                            col_year = year
                                            break
                                    if col_year:
                                        row[col] = unit_row[col]
                                else:
                                    # Include all heating columns
                                    row[col] = unit_row[col]
                        
                        if len(row) > 4:  # More than just unit_id, building_id, scenario, data_source
                            data_rows.append(row)
                else:
                    # Building-level aggregation (existing logic)
                    building_id = heating_df['building_id'].iloc[0] if 'building_id' in heating_df.columns else '0_0'
                    
                    row = {'building_id': building_id, 'scenario': scenario_name, 'data_source': 'prediction_results'}
                    
                    # Add all heating columns, filter by specific years if requested
                    for col in heating_df.columns:
                        if 'heat' in col.lower() and col not in ['unit_id', 'building_id', 'area']:
                            if specific_years:
                                # Only include if this column matches requested years
                                col_year = None
                                for year in specific_years:
                                    if str(year) in col:
                                        col_year = year
                                        break
                                if col_year:
                                    row[col] = heating_df[col].iloc[0] if len(heating_df) > 0 else 0
                            else:
                                # Include all heating columns
                                row[col] = heating_df[col].iloc[0] if len(heating_df) > 0 else 0
                    
                    if len(row) > 3:  # More than just building_id, scenario, data_source
                        data_rows.append(row)
        
        # Extract IOD data
        if wants_iod and hasattr(prediction_obj, 'iod_df'):
            iod_df = prediction_obj.iod_df
            if not iod_df.empty:
                if use_individual_units and 'unit_id' in iod_df.columns:
                    # Handle individual unit IOD data
                    for _, unit_row in iod_df.iterrows():
                        # Find existing row for this unit (from heating data) or create new
                        existing_row = None
                        for row in data_rows:
                            if (row.get('unit_id') == unit_row['unit_id'] and 
                                row.get('scenario') == scenario_name):
                                existing_row = row
                                break
                        
                        if not existing_row:
                            existing_row = {
                                'unit_id': unit_row['unit_id'],
                                'building_id': unit_row['building_id'],
                                'scenario': scenario_name,
                                'data_source': 'prediction_results'
                            }
                            data_rows.append(existing_row)
                        
                        # Add IOD columns
                        for col in iod_df.columns:
                            if 'iod' in col.lower() and col not in ['unit_id', 'building_id', 'area']:
                                if specific_years:
                                    # Only include if this column matches requested years
                                    col_year = None
                                    for year in specific_years:
                                        if str(year) in col:
                                            col_year = year
                                            break
                                    if col_year:
                                        existing_row[col] = unit_row[col]
                                else:
                                    # Include all IOD columns
                                    existing_row[col] = unit_row[col]
                else:
                    # Building-level aggregation (existing logic)
                    building_id = iod_df['building_id'].iloc[0] if 'building_id' in iod_df.columns else '0_0'
                    
                    # If we already have a row for heating, merge with it, otherwise create new
                    existing_row = None
                    for row in data_rows:
                        if row.get('building_id') == building_id and row.get('scenario') == scenario_name:
                            existing_row = row
                            break
                    
                    if not existing_row:
                        existing_row = {'building_id': building_id, 'scenario': scenario_name, 'data_source': 'prediction_results'}
                        data_rows.append(existing_row)
                    
                    # Add all IOD columns, filter by specific years if requested
                    for col in iod_df.columns:
                        if 'iod' in col.lower() and col not in ['unit_id', 'building_id', 'area']:
                            if specific_years:
                                # Only include if this column matches requested years
                                col_year = None
                                for year in specific_years:
                                    if str(year) in col:
                                        col_year = year
                                        break
                                if col_year:
                                    existing_row[col] = iod_df[col].iloc[0] if len(iod_df) > 0 else 0
                            else:
                                # Include all IOD columns
                                existing_row[col] = iod_df[col].iloc[0] if len(iod_df) > 0 else 0
        
        if data_rows:
            result_df = pd.DataFrame(data_rows)
            print(f"🎨 EXTRACT DEBUG: Extracted {len(data_rows)} rows for {scenario_name}")
            print(f"🎨 EXTRACT DEBUG: Columns: {list(result_df.columns)}")
            return result_df
        
        return None

    def _apply_building_aggregation(self, df: pd.DataFrame, aggregation_mode: str, targets: list, years: list, task: dict = None) -> pd.DataFrame:
        """
        CORRECTED building-level aggregation with proper IOD vs QHeat handling.
        
        Requirements confirmed:
        - IOD: Simple mean of zones per building (per scenario)
        - QHeat: Area-weighted mean per building (per scenario)
        - Baseline and modified calculated separately
        """
        print(f"🎨 AGGREGATION DEBUG: Mode: {aggregation_mode}")
        print(f"🎨 AGGREGATION DEBUG: Input DF shape: {df.shape}")
        print(f"🎨 AGGREGATION DEBUG: Input columns: {list(df.columns)}")
        print(f"🎨 AGGREGATION DEBUG: Targets: {targets} | Years: {years}")

        if aggregation_mode == "none" or df.empty:
            return df

        # Normalize targets to lowercase for comparisons
        targets = [t.lower() for t in targets]
        
        # Helper: determine group keys (preserve scenario separation)
        has_scenario = 'scenario' in df.columns
        has_building_id = 'building_id' in df.columns
        
        # FIXED: Handle cases where building_id might not be present in filtered data
        if has_building_id and has_scenario:
            group_keys = ['building_id', 'scenario']
        elif has_building_id:
            group_keys = ['building_id']
        elif has_scenario:
            group_keys = ['scenario']
        else:
            # If no grouping columns, skip aggregation
            group_keys = []
        
        print(f"🎨 AGGREGATION DEBUG: Has scenario: {has_scenario}")
        print(f"🎨 AGGREGATION DEBUG: Has building_id: {has_building_id}")
        print(f"🎨 AGGREGATION DEBUG: Group keys: {group_keys}")
        
        # === BUILDING-LEVEL AGGREGATION ===
        if aggregation_mode in ["building_mean", "district_mean", "time_series_mean"]:
            # Check if we already have building-level data or need to aggregate from units
            if not {'unit_id'}.issubset(df.columns):
                print("🎨 AGGREGATION DEBUG: Already at building level")
                building_df = df.copy()
            else:
                print("🎨 AGGREGATION DEBUG: Aggregating from unit level")
                
                # CORRECTED: Build aggregation dictionary with proper IOD vs QHeat logic
                building_rows = []
                
                # FIXED: Skip grouping if no group keys available
                if not group_keys:
                    print("🎨 AGGREGATION DEBUG: No group keys available, skipping aggregation")
                    building_df = df.copy()
                    print(f"🎨 AGGREGATION DEBUG: Using data as-is: {building_df.shape}")
                    return building_df
                
                # Group by building and scenario
                grouped = df.groupby(group_keys)
                
                for group_name, group_data in grouped:
                    # Create row for this building/scenario combination
                    row = {}
                    
                    # Set group key values
                    if len(group_keys) == 1:
                        row[group_keys[0]] = group_name
                    else:
                        for i, key in enumerate(group_keys):
                            row[key] = group_name[i]
                    
                    # CRITICAL CORRECTION: Different aggregation methods for different metrics
                    # FIXED: Always preserve ALL heating and IOD columns regardless of targets or years parameter
                    
                    # Process ALL heating columns found in the data, not just specific years
                    for col in group_data.columns:
                        if 'heat' in col and col != 'area':
                            if 'area' in group_data.columns:
                                # QHeat: Area-weighted mean
                                # Formula: Σ(zone_area × zone_qheat) / Σ(zone_area)
                                total_weighted_heat = (group_data[col] * group_data['area']).sum()
                                total_area = group_data['area'].sum()
                                if total_area > 0:
                                    row[col] = total_weighted_heat / total_area
                                else:
                                    row[col] = 0.0
                            else:
                                # No area column available, use simple mean
                                row[col] = group_data[col].mean()
                            #print(f"🎨 QHEAT PRESERVED: Building {row.get('building_id', 'unknown')}, {col}: {row[col]:.2f}")
                    
                    # Process ALL IOD columns found in the data, not just specific years
                    for col in group_data.columns:
                        if 'iod' in col:
                            # IOD: Simple mean of zones
                            # Formula: Σ(zone_iod) / count(zones)
                            row[col] = group_data[col].mean()
                            #print(f"🎨 IOD PRESERVED: Building {row.get('building_id', 'unknown')}, {col}: {row[col]:.2f}")
                    
                    # Also check if targets specifically request certain metrics
                    for t in targets:
                        if t.lower() == "heating":
                            # Already handled above
                            pass
                        elif t.lower() == "iod":
                            # Already handled above
                            pass
                    
                    # CRITICAL FIX: Preserve U-value columns and other building properties
                    # These should be the same for all units in a building, so take the first value
                    u_value_cols = ['uWall', 'uWindow', 'uRoof', 'uGroundFloor', 'u_wall', 'u_roof', 'u_window']
                    for col in u_value_cols:
                        if col in group_data.columns:
                            # U-values should be the same for all units in a building, take first non-null value
                            row[col] = group_data[col].dropna().iloc[0] if not group_data[col].dropna().empty else None
                            #print(f"🎨 U-VALUE DEBUG: Building {row.get('building_id', 'unknown')}, {col}: {row[col]}")
                    
                    # Keep other building-level properties (excluding OBJECTID - ESRI map metadata)
                    # FIXED: Include SHGCWindow and other building properties
                    building_props = ['SHGCWindow', 'Infiltration', 'boilerEfficiency', 'HeatSet', 'NumberOfPeople', 'LightDens', 'equipDens']
                    for col in building_props:
                        if col in group_data.columns:
                            # Building properties should be the same for all units in a building, take first non-null value
                            row[col] = group_data[col].dropna().iloc[0] if not group_data[col].dropna().empty else None
                            #print(f"🎨 BUILDING PROP DEBUG: Building {row.get('building_id', 'unknown')}, {col}: {row[col]}")
                    
                    # Keep total area at building level (sum of all zones)
                    if 'area' in group_data.columns:
                        row['area'] = group_data['area'].sum()
                    
                    building_rows.append(row)
                
                building_df = pd.DataFrame(building_rows)
                print(f"🎨 AGGREGATION DEBUG: Building aggregation result: {building_df.shape}")
                print(f"🎨 AGGREGATION DEBUG: Building DF columns: {list(building_df.columns)}")
                
                # Debug: Check if heating columns are present
                heating_cols = [col for col in building_df.columns if '_heat' in col]
                iod_cols = [col for col in building_df.columns if '_iod' in col]
                print(f"🎨 AGGREGATION DEBUG: Heating columns found: {heating_cols}")
                print(f"🎨 AGGREGATION DEBUG: IOD columns found: {iod_cols}")
                
                # Show sample of aggregated data for verification
                if not building_df.empty:
                    print("🎨 AGGREGATION SAMPLE:")
                    print(building_df.head())

            # === DISTRICT MEAN (one row per scenario) ===
            # CRITICAL FIX: Don't use district_mean for time-series visualizations
            # BUT: Scatter plots need individual data points, not aggregated time-series
            is_time_series_viz = False
            if task:
                x_axis = task.get('x_axis', '')
                y_axis = task.get('y_axis', '')
                graph_type = task.get('graph_type', '')
                
                # Detect time-series visualizations (line/bar charts with year axis)
                # CRITICAL: Exclude scatter plots - they need individual building data points
                is_line_or_bar_chart = graph_type in ['line', 'bar']
                
                is_time_series_viz = (
                    is_line_or_bar_chart and (
                        x_axis == 'year' or  # X-axis is explicitly year
                        y_axis in ['percentage_reduction', 'reduction', 'savings'] or  # Y-axis needs year-by-year comparison
                        ('year' in str(task.get('clean_data_query', '')).lower() and len(years) > 1)  # Multi-year request
                    )
                )
                
                if is_time_series_viz:
                    print(f"🎨 AGGREGATION OVERRIDE: Detected time-series {graph_type} (x={x_axis}, y={y_axis})")
                    print(f"🎨 AGGREGATION OVERRIDE: Changing district_mean → time_series_mean to preserve year data")
                    aggregation_mode = "time_series_mean"
                elif graph_type == 'scatter' and aggregation_mode == "district_mean":
                    print(f"🎨 AGGREGATION OVERRIDE: Scatter plot detected - keeping individual building data")
                    print(f"🎨 AGGREGATION OVERRIDE: Changing district_mean → building_mean to preserve data points")
                    aggregation_mode = "building_mean"
            
            if aggregation_mode == "district_mean" and not is_time_series_viz:
                return self._create_district_aggregation_corrected(building_df, targets, years, has_scenario)

            # === TIME SERIES MEAN (per year & scenario) ===
            if aggregation_mode == "time_series_mean":
                return self._create_time_series_aggregation_corrected(building_df, targets, years, has_scenario)
            
            # === FALLBACK: If multi-year scenario comparison, force time series aggregation ===
            # UNIVERSAL FALLBACK CONDITIONS: Auto-aggregate ANY large dataset 
            fallback_conditions = [
                has_scenario and len(years) > 3 and task and any(keyword in task.get('clean_data_query', '').lower() for keyword in ['district mean', 'mean', 'average']),
                building_df.shape[0] > 5000 and has_scenario and len(years) > 5,  # Large dataset with scenarios and years
                has_scenario and len(years) > 8 and task and task.get('graph_type') == 'scatter',  # Multi-year scatter with scenarios
                building_df.shape[0] > 10000 and len(years) > 5,  # Very large single-scenario datasets
                len(years) > 10 and task and task.get('graph_type') == 'scatter'  # All years (13) for any scenario count
            ]
            
            if any(fallback_conditions):
                print("🎨 FALLBACK DEBUG: Forcing time series aggregation - large multi-year scenario dataset detected")
                print(f"🎨 FALLBACK DEBUG: Dataset size: {building_df.shape[0]}, Scenarios: {has_scenario}, Years: {len(years)}")
                return self._create_time_series_aggregation_corrected(building_df, targets, years, has_scenario)

            # CRITICAL: Check if this is a multi-year visualization request
            # For multi-year scatter/bar plots, transform to long format
            if (task and task.get('color_by') == 'year' and 
                len(years) > 1 and 
                task.get('graph_type') in ['scatter', 'bar']):
                
                print(f"🎨 MULTI-YEAR DEBUG: Transforming to long format for {len(years)} years")
                return self._transform_to_long_format(building_df, targets, years, has_scenario)
            
            # Default (building_mean): return building-level data
            return building_df

        # If we reach here, fall back to original df
        return df

    def _create_district_aggregation_corrected(self, building_df: pd.DataFrame, targets: list, years: list, has_scenario: bool) -> pd.DataFrame:
        """
        CORRECTED district-level aggregation respecting IOD vs QHeat differences
        """
        out_rows = []
        
        if has_scenario:
            scenario_groups = building_df.groupby('scenario')
        else:
            scenario_groups = [('Current Data', building_df)]

        for scen, buildings_in_scenario in scenario_groups:
            row = {'district': 'BahÃ§elievler'}
            if has_scenario:
                row['scenario'] = scen

            for y in years:
                for t in targets:
                    if t.lower() == "heating":
                        # CHECK BOTH FORMATS: {year}_heat AND building_{year}_heat
                        heat_col = f"{y}_heat"
                        building_heat_col = f"building_{y}_heat"
                        
                        target_col = None
                        if heat_col in buildings_in_scenario.columns:
                            target_col = heat_col
                        elif building_heat_col in buildings_in_scenario.columns:
                            target_col = building_heat_col
                            
                        if target_col and 'area' in buildings_in_scenario.columns:
                            # District QHeat: Area-weighted mean across buildings
                            # Each building already has area-weighted mean of its zones
                            # Now we area-weight across buildings
                            total_area = buildings_in_scenario['area'].sum()
                            if total_area > 0:
                                district_heat = (buildings_in_scenario[target_col] * buildings_in_scenario['area']).sum() / total_area
                            else:
                                district_heat = 0.0
                            
                            # Always store with standard name (without building_ prefix) for consistency
                            row[heat_col] = district_heat
                            print(f"🏢 DISTRICT QHEAT DEBUG: Scenario {scen}, Year {y}: {district_heat:.2f} (area-weighted across buildings)")
                    
                    elif t.lower() == "iod":
                        # CHECK BOTH FORMATS: {year}_iod AND building_{year}_iod
                        iod_col = f"{y}_iod"
                        building_iod_col = f"building_{y}_iod"
                        
                        target_col = None
                        if iod_col in buildings_in_scenario.columns:
                            target_col = iod_col
                        elif building_iod_col in buildings_in_scenario.columns:
                            target_col = building_iod_col
                            
                        if target_col:
                            # District IOD: Simple mean across buildings
                            # Each building already has simple mean of its zones
                            # Now we take simple mean across buildings
                            district_iod = buildings_in_scenario[target_col].mean()
                            
                            # Always store with standard name (without building_ prefix) for consistency
                            row[iod_col] = district_iod
                            print(f"🏢 DISTRICT IOD DEBUG: Scenario {scen}, Year {y}: {district_iod:.2f} (simple mean across buildings)")
                        
            out_rows.append(row)

        result_df = pd.DataFrame(out_rows)
        print(f"🎨 DISTRICT DEBUG: District aggregation result: {result_df.shape}")
        return result_df

    def _transform_to_long_format(self, building_df: pd.DataFrame, targets: list, years: list, has_scenario: bool) -> pd.DataFrame:
        """
        Transform wide format data (2020_heat, 2050_heat, 2080_heat) to long format 
        for multi-year visualizations where year is used as color.
        """
        print(f"🎨 TRANSFORM DEBUG: Input shape: {building_df.shape}")
        print(f"🎨 TRANSFORM DEBUG: Input columns: {list(building_df.columns)}")
        print(f"🎨 TRANSFORM DEBUG: Targets: {targets}, Years: {years}")
        
        # Debug: Check for heating and IOD columns in input
        input_heating_cols = [col for col in building_df.columns if '_heat' in col]
        input_iod_cols = [col for col in building_df.columns if '_iod' in col]
        print(f"🎨 TRANSFORM DEBUG: Input heating columns: {input_heating_cols}")
        print(f"🎨 TRANSFORM DEBUG: Input IOD columns: {input_iod_cols}")
        
        long_rows = []
        

        # İLKE BURYAA BAK !!!!!!!!!
        # Process each building
        for _, building_row in building_df.iterrows():
            building_id = building_row.get('building_id', 'unknown')
            scenario = building_row.get('scenario', 'Current Data')
            
            # Create one row per year for this building
            for year in years:
                row = {
                    'building_id': building_id,
                    'year': year
                }
                
                if has_scenario:
                    row['scenario'] = scenario
                
                # Extract year-specific data for ALL available metrics (not just targets)
                # DYNAMIC ROBUST COLUMN EXTRACTION
                # Instead of hardcoding every possible prefix/suffix, iterate columns to find matches
                
                # Setup targets to look for
                metric_map = {
                    'heating': ['heat'],  # Keywords to look for
                    'IOD': ['iod']
                }
                
                # Helper to find best column match
                def find_best_column(row_keys, year_str, keywords):
                    matches = []
                    for col in row_keys:
                        col_lower = col.lower()
                        # specific year match (e.g. '2020') AND keyword match (e.g. 'heat')
                        if year_str in col and any(k in col_lower for k in keywords):
                            matches.append(col)
                    
                    if not matches:
                        return None
                        
                    # Prioritize columns with 'total' or 'avg' or 'kwh' as they are likely aggregated
                    # Tie-breaker: prefer shorter names (usually cleaner) or specific expected patterns
                    # For now, just picking the first specific match that looks like a data column
                    # Priority: 1. Contains 'total'/'sum' (if heating) 2. Contains 'avg' (if iod) 3. any match
                    
                    sorted_matches = sorted(matches, key=lambda x: (
                        0 if 'total' in x.lower() or 'sum' in x.lower() else 1, # Priority to total/sum
                        0 if 'avg' in x.lower() or 'mean' in x.lower() else 1,  # Priority to avg/mean
                        len(x) # Prefer shorter names if flags are equal
                    ))
                    return sorted_matches[0]

                # Extract Heating
                heat_col_name = find_best_column(building_row.keys(), str(year), metric_map['heating'])
                if heat_col_name:
                    row['heating'] = building_row[heat_col_name]
                
                # Extract IOD
                iod_col_name = find_best_column(building_row.keys(), str(year), metric_map['IOD'])
                if iod_col_name:
                    row['IOD'] = building_row[iod_col_name]
                
                # Backward compatibility for 'targets' loop (just ensures keys exist)
                for target in targets:
                    t_lower = target.lower()
                    if t_lower == 'heating' and 'heating' not in row:
                        # try one more fallback?
                        pass
                    elif t_lower == 'iod' and 'IOD' not in row:
                        pass
                
                # Preserve other properties (excluding OBJECTID - ESRI map metadata)
                for col in ['area']:
                    if col in building_row:
                        row[col] = building_row[col]
                
                long_rows.append(row)
        
        result_df = pd.DataFrame(long_rows)
        print(f"🎨 TRANSFORM DEBUG: Output shape: {result_df.shape}")
        print(f"🎨 TRANSFORM DEBUG: Output columns: {list(result_df.columns)}")
        if not result_df.empty:
            print("🎨 TRANSFORM SAMPLE:")
            print(result_df.head())
        
        return result_df

    def _create_time_series_aggregation_corrected(self, building_df: pd.DataFrame, targets: list, years: list, has_scenario: bool) -> pd.DataFrame:
        """
        CORRECTED time series aggregation for line graphs - preserves IOD vs QHeat logic
        """
        # Create rows for each year/scenario combination
        time_series_rows = []
        
        if has_scenario:
            scenario_groups = building_df.groupby('scenario')
        else:
            scenario_groups = [('Current Data', building_df)]
        
        for scen, buildings_in_scenario in scenario_groups:
            for y in years:
                for t in targets:
                    row = {
                        'year': y,
                        'metric': t.lower(),
                        'scenario': scen if has_scenario else 'Current Data'
                    }
                    
                    if t.lower() == "heating":
                        heat_col = f"{y}_heat"
                        building_heat_col = f"building_{y}_heat"
                        
                        target_col = None
                        if heat_col in buildings_in_scenario.columns:
                            target_col = heat_col
                        elif building_heat_col in buildings_in_scenario.columns:
                            target_col = building_heat_col
                            
                        if target_col:
                            # SIMPLE: Just take the mean - same as IOD
                            ts_heat = buildings_in_scenario[target_col].mean()
                            row['value'] = ts_heat
                            print(f"📈 TIME SERIES HEATING: {scen}, {y}: {ts_heat:.2f}")
                    
                    elif t.lower() == "iod":
                        iod_col = f"{y}_iod"
                        building_iod_col = f"building_{y}_iod"
                        
                        target_col = None
                        if iod_col in buildings_in_scenario.columns:
                            target_col = iod_col
                        elif building_iod_col in buildings_in_scenario.columns:
                            target_col = building_iod_col
                            
                        if target_col:
                            # Time series IOD: Simple mean across buildings
                            ts_iod = buildings_in_scenario[target_col].mean()
                            row['value'] = ts_iod
                            print(f"📈 TIME SERIES IOD: {scen}, {y}: {ts_iod:.2f}")
                    
                    if 'value' in row:
                        time_series_rows.append(row)
        
        ts_df = pd.DataFrame(time_series_rows)
        print(f"🎨 TIME SERIES DEBUG: Result shape: {ts_df.shape}")
        if not ts_df.empty:
            print("🎨 TIME SERIES SAMPLE:")
            print(ts_df.head())
        
        return ts_df

    # VERIFICATION FUNCTIONS
    def verify_aggregation_logic(self, df_before: pd.DataFrame, df_after: pd.DataFrame, aggregation_mode: str):
        """
        Verification function to check if aggregation logic is correct
        """
        print("\n" + "="*50)
        print("AGGREGATION VERIFICATION")
        print("="*50)
        
        if 'scenario' in df_before.columns:
            scenarios = df_before['scenario'].unique()
            for scenario in scenarios:
                print(f"\n📊 SCENARIO: {scenario}")
                
                scenario_before = df_before[df_before['scenario'] == scenario]
                scenario_after = df_after[df_after['scenario'] == scenario]
                
                if 'building_id' in scenario_before.columns:
                    buildings = scenario_before['building_id'].unique()
                    
                    for building in buildings[:3]:  # Check first 3 buildings
                        print(f"\n🏢 Building {building}:")
                        
                        building_zones = scenario_before[scenario_before['building_id'] == building]
                        building_agg = scenario_after[scenario_after['building_id'] == building]
                        
                        if not building_zones.empty and not building_agg.empty:
                            # Check QHeat aggregation
                            if '2020_heat' in building_zones.columns and 'area' in building_zones.columns:
                                manual_qheat = (building_zones['2020_heat'] * building_zones['area']).sum() / building_zones['area'].sum()
                                agg_qheat = building_agg['2020_heat'].iloc[0]
                                print(f"  QHeat - Manual: {manual_qheat:.4f}, Aggregated: {agg_qheat:.4f}, Match: {abs(manual_qheat - agg_qheat) < 0.001}")
                            
                            # Check IOD aggregation  
                            if '2020_iod' in building_zones.columns:
                                manual_iod = building_zones['2020_iod'].mean()
                                agg_iod = building_agg['2020_iod'].iloc[0]
                                print(f"  IOD - Manual: {manual_iod:.4f}, Aggregated: {agg_iod:.4f}, Match: {abs(manual_iod - agg_iod) < 0.001}")
        
        print("\n" + "="*50)


    def _decide_data_source(self, state: VisualizationSubgraphState) -> dict:
        """Enhanced data source selection with proper aggregation"""
        task = state.parsed_task
        pred = state.prediction_state
        
        print(f"🎨 VIZ DEBUG: _decide_data_source called")
        print(f"🎨 VIZ DEBUG: sql_data type: {type(state.sql_data)}")
        print(f"🎨 VIZ DEBUG: prediction_state type: {type(state.prediction_state)}")
        print(f"🎨 VIZ DEBUG: task parameters: {task}")
        
        # CRITICAL: Detect correlation matrix data format
        # First check if sql_data is a DataFrame (not an error dict)
        if state.sql_data is not None and isinstance(state.sql_data, pd.DataFrame):
            df_columns = set(state.sql_data.columns)
            is_correlation_data = (
                'Variable1' in df_columns and 
                'Variable2' in df_columns and 
                'Correlation' in df_columns
            )
            
            if is_correlation_data:
                print(f"🎨 VIZ DEBUG: ✓ DETECTED CORRELATION MATRIX DATA FORMAT")
                print(f"🎨 VIZ DEBUG: Columns: {list(state.sql_data.columns)}")
                print(f"🎨 VIZ DEBUG: Shape: {state.sql_data.shape}")
                print(f"🎨 VIZ DEBUG: Skipping aggregation - using pre-calculated correlation data")
                
                # Return the correlation data directly without any aggregation
                df = state.sql_data.copy()
                
                # Ensure scenario column exists
                if 'Scenario' not in df.columns and 'scenario' in df.columns:
                    df['Scenario'] = df['scenario']
                elif 'Scenario' not in df.columns:
                    df['Scenario'] = 'Current Data'
                
                print(f"🎨 VIZ DEBUG: Returning correlation data, shape: {df.shape}")
                print(f"🎨 VIZ DEBUG: Sample data:")
                print(df.head())
                
                return {"dataframe": df, "is_correlation_matrix": True}
        elif state.sql_data is not None and isinstance(state.sql_data, dict):
            # sql_data is an error dict, not a DataFrame
            print(f"🎨 VIZ DEBUG: sql_data is a dict (likely error), keys: {state.sql_data.keys()}")
            if 'error' in state.sql_data:
                return {"error_info": state.sql_data.get('error', 'Unknown error in sql_data')}
        
        use_prediction = task.get("use_prediction", False)
        compare_scenarios = task.get("compare_scenarios", False)
        use_cached_data = task.get("use_cached_data", False)
        
        print(f"🎨 VIZ DEBUG: CRITICAL FLAGS: use_prediction={use_prediction}, compare_scenarios={compare_scenarios}, use_cached_data={use_cached_data}")
        aggregation_mode = task.get("aggregation_mode", "building_mean")  # Default to building aggregation
        
        # CRITICAL FIX: Smart aggregation based on data scale
        graph_type = task.get("graph_type", "scatter")
        years = task.get("years", [2020])
        
        # For scatter plots with scenarios: single year = show all buildings, multiple years = aggregate
        if graph_type == "scatter" and compare_scenarios and state.sql_data is not None:
            if len(years) == 1:
                # Single year: show individual buildings with scenario colors (manageable data size)
                print(f"🎨 VIZ DEBUG: SINGLE YEAR SCATTER: Using 'none' aggregation for individual building points")
                print(f"🎨 VIZ DEBUG: SMART AGGREGATION CONDITIONS: graph_type={graph_type}, compare_scenarios={compare_scenarios}, len(years)={len(years)}, years={years}")
                aggregation_mode = "none"
            else:
                # Multiple years: aggregate to avoid data explosion (590 × 2 × N years)
                print(f"🎨 VIZ DEBUG: MULTI-YEAR SCATTER: Using 'building_mean' aggregation to prevent {len(years)} × scenarios data explosion")
                aggregation_mode = "building_mean"
        
        # CRITICAL: Force building_mean for general queries, but preserve smart aggregation decisions
        elif aggregation_mode == "none" and not (graph_type == "scatter" and compare_scenarios and len(years) == 1):
            # Check if user explicitly requested zone/unit level data
            query_lower = str(state.task).lower()
            explicit_zone_requests = ["individual units", "zones", "unit-level", "zone-level", "each unit", "per unit"]
            
            if not any(phrase in query_lower for phrase in explicit_zone_requests):
                print(f"🎨 VIZ DEBUG: Overriding aggregation_mode from 'none' to 'building_mean' for consistency with classic mode")
                aggregation_mode = "building_mean"
            else:
                print(f"🎨 VIZ DEBUG: Keeping aggregation_mode 'none' due to explicit zone request")
        
        # FIXED: Override aggregation mode for cached filter data to avoid grouping issues
        if use_cached_data and state.sql_data is not None and 'building_id' not in state.sql_data.columns:
            print(f"🎨 VIZ DEBUG: Cached data missing building_id, overriding aggregation_mode to 'none'")
            aggregation_mode = "none"
            
        targets = task.get("targets", ["heating"])
        years = task.get("years", [2020])
        
        # CRITICAL FIX: Map column names from parsing format to actual data column names
        target_mapping = {
            'u_wall': 'uWall',
            'u_roof': 'uRoof', 
            'u_window': 'uWindow',
            'u_ground': 'uGroundFloor'
        }
        
        # Apply mapping to targets
        mapped_targets = []
        for target in targets:
            mapped_target = target_mapping.get(target, target)
            mapped_targets.append(mapped_target)
            if target != mapped_target:
                print(f"🎨 COLUMN MAPPING: {target} → {mapped_target}")
        
        targets = mapped_targets

        if use_prediction and pred:
            if compare_scenarios:
                baseline = pred.filtered_baseline_df
                modified_list = pred.filtered_modified_df

                if baseline is not None and modified_list:
                    baseline = baseline.copy()
                    baseline["scenario"] = "Baseline"

                    modified_dfs = []
                    for i, df in enumerate(modified_list):
                        df = df.copy()
                        df["scenario"] = f"Modified {i+1}" if len(modified_list) > 1 else "Modified"
                        modified_dfs.append(df)

                    mod_combined = pd.concat(modified_dfs, ignore_index=True)
                    df = pd.concat([baseline, mod_combined], ignore_index=True)
                    
                    # Apply aggregation
                    df = self._apply_building_aggregation(df, aggregation_mode, targets, years, task)
                    
                    return {"dataframe": df}

            elif pred.filtered_modified_df:
                df = pred.filtered_modified_df[0].copy()
                df["scenario"] = "Modified"
                df = self._apply_building_aggregation(df, aggregation_mode, targets, years, task)
                return {"dataframe": df}

            elif pred.filtered_baseline_df is not None:
                df = pred.filtered_baseline_df.copy()
                df["scenario"] = "Baseline"
                df = self._apply_building_aggregation(df, aggregation_mode, targets, years, task)
                return {"dataframe": df}

        elif state.sql_data is not None:
            # CRITICAL FIX: Handle case where sql_data might still be a dict
            if isinstance(state.sql_data, dict):
                if 'data' in state.sql_data and isinstance(state.sql_data['data'], pd.DataFrame):
                    print(f"🎨 VIZ DEBUG: sql_data is dict, extracting DataFrame from 'data' key")
                    df = state.sql_data['data'].copy()
                else:
                    print(f"🎨 VIZ DEBUG: sql_data is unexpected dict format: {state.sql_data.keys()}")
                    return {"error_info": "sql_data is in unexpected dict format"}
            elif isinstance(state.sql_data, pd.DataFrame):
                df = state.sql_data.copy()
            else:
                return {"error_info": f"sql_data has unexpected type: {type(state.sql_data)}"}
            
            # Add scenario if not present
            if 'scenario' not in df.columns:
                df["scenario"] = "Current Data"
            
            print(f"🎨 VIZ DEBUG: Using SQL data, shape: {df.shape}")
            print(f"🎨 VIZ DEBUG: Applying aggregation mode: {aggregation_mode}")
            
            # Apply aggregation
            df = self._apply_building_aggregation(df, aggregation_mode, targets, years, task)
            
            print(f"🎨 VIZ DEBUG: After aggregation, shape: {df.shape}")
            print(f"🎨 VIZ DEBUG: After aggregation, columns: {list(df.columns)}")
            print(f"🎨 VIZ DEBUG: After aggregation, sample data:")
            print(df.head())
            print(f"🎨 VIZ DEBUG: After aggregation, data types: {df.dtypes.to_dict()}")
            return {"dataframe": df}

        return {"error_info": "No available data to visualize."}

    def _infer_column_types(self, state: VisualizationSubgraphState) -> dict:
        """Enhanced column type inference"""
        df = state.dataframe
        if df is None or df.empty:
            return {"error_info": "No data available for column type inference."}

        column_types = {}

        for col in df.columns:
            if col in {"unit_id", "building_id", "district", "scenario", "metric"}:
                column_types[col] = "categorical"
            elif col == "year":
                column_types[col] = "temporal_numeric"
            elif pd.api.types.is_numeric_dtype(df[col]):
                if any(year in col for year in map(str, range(2020, 2100))):
                    column_types[col] = "numeric_time_series"
                elif col.lower() in ["area", "qheating", "iod", "heating", "value"]:
                    column_types[col] = "numeric_primary"
                elif col.startswith("u") and len(col) < 10:  # U-values
                    column_types[col] = "numeric_uvalue"
                else:
                    column_types[col] = "numeric"
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                column_types[col] = "temporal"
            elif df[col].nunique() <= 30:
                column_types[col] = "categorical"
            else:
                column_types[col] = "text"

        print(f"🎨 VIZ DEBUG: Column types: {column_types}")
        return {"column_types": column_types}

    def _build_visualization_plans(self, state: VisualizationSubgraphState) -> dict:
        """Fixed visualization planning with better column selection"""
        if state.parsed_task is None or state.dataframe is None or state.column_types is None:
            return {"error_info": "Missing parsed_task, dataframe, or column_types."}

        parsed_task = state.parsed_task
        column_types = state.column_types
        df = state.dataframe

        print(f"🎨 PLAN DEBUG: DataFrame shape: {df.shape}")
        print(f"🎨 PLAN DEBUG: DataFrame columns: {list(df.columns)}")
        print(f"🎨 PLAN DEBUG: Parsed task: {parsed_task}")

        # Smart chart selection based on data structure
        graph_type = parsed_task.get("graph_type", "auto")
        targets = parsed_task.get("targets", ["heating"])
        color_by = parsed_task.get("color_by", "none")
        x_axis = parsed_task.get("x_axis")
        y_axis = parsed_task.get("y_axis")

        # Auto-detect best visualization
        if graph_type == "auto":
            if "year" in df.columns and len(df['year'].unique()) > 1:
                graph_type = "line"  # Time series
            elif "scenario" in df.columns and len(df['scenario'].unique()) > 1:
                graph_type = "bar"   # Comparison
            elif len(targets) > 1:
                graph_type = "scatter"  # Multi-metric
            else:
                graph_type = "bar"   # Default

        # CRITICAL FIX: Handle multi-series U-values FIRST (before Y-axis selection)
        print(f"🎨 PRE-LOGIC DEBUG: y_axis = {y_axis}")
        print(f"🎨 PRE-LOGIC DEBUG: multi_uvalues flag = {parsed_task.get('multi_uvalues', False)}")
        
        if parsed_task.get("multi_uvalues", False):
            print(f"🎨 MULTI-UVALUES DEBUG: Detected multi_uvalues=True, overriding Y-axis logic")
            print(f"🎨 MULTI-UVALUES DEBUG: Available df columns = {list(df.columns)}")
            
            # For multi-series U-values plots, we need to restructure the logic
            # Find U-value columns and target metric columns
            available_u_values = [col for col in df.columns if col.startswith("u")]
            print(f"🎨 MULTI-UVALUES DEBUG: All df columns: {list(df.columns)}")
            print(f"🎨 MULTI-UVALUES DEBUG: U-value detection check: {[col for col in df.columns if col.startswith('u')]}")
            
            # CRITICAL FIX: Prioritize heating columns over SHGCWindow for Y-axis
            heating_cols = [col for col in df.columns if 'heat' in col.lower()]
            iod_cols = [col for col in df.columns if 'iod' in col.lower()]
            other_cols = [col for col in df.columns if col in ['SHGCWindow']]
            
            # Prioritize: heating > iod > other (SHGCWindow)
            available_target_metrics = heating_cols + iod_cols + other_cols
            
            print(f"🎨 MULTI-UVALUES DEBUG: available_u_values = {available_u_values}")
            print(f"🎨 MULTI-UVALUES DEBUG: available_target_metrics = {available_target_metrics}")
            
            if available_u_values and available_target_metrics:
                print(f"🎨 MULTI-UVALUES DEBUG: Setting up multi-series scatter plot")
                # Set up multi-series scatter plot
                x_axis = "u_values"  # Special indicator
                y_axis = available_target_metrics[0]  # Use first available target metric
                color_by = "u_value_type"
                multiple_u_value_columns = available_u_values
                
                # Create the plan with multi-series info
                plan = {
                    "plot_type": graph_type,
                    "x": x_axis,
                    "y": y_axis,
                    "color": color_by,
                    "title": parsed_task.get("plot_title", "Multi-Series U-Values Correlation"),
                    "x_label": "U-Values",
                    "y_label": y_axis.replace("_", " ").title(),
                    "color_label": "U-Value Type",
                    "theme_applied": True,
                    "highlight_enabled": parsed_task.get("highlight_entity") is not None,
                    "multiple_u_value_columns": multiple_u_value_columns,
                    "is_multi_series_scatter": True
                }
                
                print(f"🎨 MULTI-UVALUES DEBUG: Created multi-series plan: {plan}")
                return {"parsed_plans": [plan]}
            else:
                print(f"🎨 MULTI-UVALUES DEBUG: Insufficient data for multi-series, falling back to normal logic")
        
        # CRITICAL FIX: Better Y-axis selection for heating data
        if not y_axis:
            # Priority order for Y-axis selection
            y_axis_candidates = []
            
            print(f"🎨 TARGETS DEBUG: Processing targets = {targets}")
            print(f"🎨 TARGETS DEBUG: Available df columns = {list(df.columns)}")
            
            # Look for specific columns based on targets and year context
            for target in targets:
                print(f"🎨 TARGETS DEBUG: Processing target = {target}")
                if target.lower() == "heating":
                    # Look for year-specific heating columns
                    heat_cols = [col for col in df.columns if "heat" in col.lower()]
                    if heat_cols:
                        # FIXED: Enhanced year detection - check for all possible years
                        year_priority_cols = []
                        other_heat_cols = []
                        
                        for col in sorted(heat_cols):
                            # Check for any year pattern (2020-2080)
                            has_year = any(f"{year}_" in col for year in range(2020, 2081, 5))
                            if has_year:
                                year_priority_cols.append(col)
                            else:
                                other_heat_cols.append(col)
                        
                        # Add year-specific columns first, then others
                        y_axis_candidates.extend(year_priority_cols)
                        y_axis_candidates.extend(other_heat_cols)
                        print(f"🎨 PLAN DEBUG: Found heat columns: {heat_cols}")
                        print(f"🎨 PLAN DEBUG: Year-specific heat cols: {year_priority_cols}")
                
                elif target.lower() == "iod":
                    iod_cols = [col for col in df.columns if "iod" in col.lower()]
                    y_axis_candidates.extend(iod_cols)
                    
                # CRITICAL FIX: Handle U-value targets (mapped to uWall, uWindow, etc.)
                elif target in ["uWall", "uWindow", "uRoof", "uGroundFloor"]:
                    if target in df.columns:
                        y_axis_candidates.append(target)
                        print(f"🎨 PLAN DEBUG: Found U-value column: {target}")
                
                # Handle unmapped u-value targets as fallback
                elif target.startswith("u_"):
                    mapped_col = target.replace("u_", "u").replace("u_wall", "uWall").replace("u_roof", "uRoof").replace("u_window", "uWindow")
                    if mapped_col in df.columns:
                        y_axis_candidates.append(mapped_col)
                        print(f"🎨 PLAN DEBUG: Mapped U-value column: {target} → {mapped_col}")
            
            # Fallback to any numeric column
            if not y_axis_candidates:
                for col, col_type in column_types.items():
                    if "numeric" in col_type and col not in ["area", "building_id", "unit_id"]:
                        y_axis_candidates.append(col)
            
            # CRITICAL FIX: Handle multiple U-values based on multi_uvalues flag
            print(f"🎨 MULTI-UVALUES DEBUG: multi_uvalues flag = {parsed_task.get('multi_uvalues', False)}")
            print(f"🎨 MULTI-UVALUES DEBUG: y_axis_candidates = {y_axis_candidates}")
            if parsed_task.get("multi_uvalues", False):
                print(f"🎨 MULTI-UVALUES DEBUG: Entering multi-uvalues logic")
                # This is a multi-series U-values scatter plot request
                u_value_cols = [col for col in y_axis_candidates if col.startswith("u")]
                target_metric_cols = [col for col in y_axis_candidates if not col.startswith("u")]
                print(f"🎨 MULTI-UVALUES DEBUG: u_value_cols = {u_value_cols}")
                print(f"🎨 MULTI-UVALUES DEBUG: target_metric_cols = {target_metric_cols}")
                
                if u_value_cols and target_metric_cols:
                    print(f"🎨 PLAN DEBUG: Multi-U-values scatter plot detected")
                    print(f"🎨 PLAN DEBUG: U-value columns: {u_value_cols}")
                    print(f"🎨 PLAN DEBUG: Target metric columns: {target_metric_cols}")
                    
                    # For scatter plots: set up multi-series data structure
                    if graph_type == "scatter":
                        y_axis = target_metric_cols[0]  # Y-axis is the target metric
                        x_axis = "u_values"  # Special indicator for multiple U-value series
                        multiple_u_value_columns = u_value_cols
                        color_by = "u_value_type"  # Color by U-value type
                        print(f"🎨 PLAN DEBUG: Multi-series scatter: Y={y_axis}, U-values={u_value_cols}")
                    else:
                        # For other plot types, use the existing logic
                        y_axis = "multiple_u_values"
                        multiple_columns = u_value_cols
                else:
                    y_axis = y_axis_candidates[0] if y_axis_candidates else "value"
                    multiple_columns = None
            elif len(y_axis_candidates) > 1 and any(col.startswith("u") for col in y_axis_candidates):
                # Multiple U-values requested - create a special plan for multiple plots
                print(f"🎨 PLAN DEBUG: Multiple U-values detected: {y_axis_candidates}")
                print(f"🎨 PLAN DEBUG: Creating multi-plot plan for different {graph_type}s")
                y_axis = "multiple_u_values"  # Special indicator for multiple plots
                # Store all candidates for the code generation phase
                multiple_columns = y_axis_candidates
            else:
                y_axis = y_axis_candidates[0] if y_axis_candidates else "value"
                multiple_columns = None
                
            print(f"🎨 PLAN DEBUG: Selected Y-axis: {y_axis} from candidates: {y_axis_candidates}")

        # Determine X-axis
        if not x_axis:
            # Special handling for histograms - use the value column for distribution
            if graph_type == "histogram" and y_axis_candidates:
                # For distribution histograms, use the first value column as x-axis
                x_axis = y_axis_candidates[0]
                y_axis = None  # Histograms don't need y-axis for distribution
                print(f"🎨 HISTOGRAM DEBUG: Using {x_axis} as x-axis for distribution histogram")
            elif "year" in df.columns:
                x_axis = "year"
            elif "building_id" in df.columns:
                x_axis = "building_id"
            elif "district" in df.columns:
                x_axis = "district"
            elif "scenario" in df.columns:
                x_axis = "scenario"
            else:
                x_axis = df.columns[0] if len(df.columns) > 0 else "index"

        # Determine color
        if color_by == "none":
            if "scenario" in df.columns and len(df['scenario'].unique()) > 1:
                color_by = "scenario"
            elif "metric" in df.columns and len(df['metric'].unique()) > 1:
                color_by = "metric"
            elif "year" in df.columns and len(df['year'].unique()) > 1 and graph_type != "line":
                color_by = "year"

        # Handle multi-dimensional visualization (color + symbol)
        symbol_by = parsed_task.get("symbol_by", "none")
        
        # Generate plan
        plan = {
            "plot_type": graph_type,
            "x": x_axis,
            "y": y_axis,
            "color": color_by if color_by != "none" else None,
            "symbol": symbol_by if symbol_by != "none" else None,
            "title": parsed_task.get("plot_title", "Data Visualization"),
            "x_label": x_axis.replace("_", " ").title() if x_axis else "Value",
            "y_label": y_axis.replace("_", " ").title() if y_axis else "Count",
            "color_label": color_by.replace("_", " ").title() if color_by and color_by != "none" else None,
            "symbol_label": symbol_by.replace("_", " ").title() if symbol_by and symbol_by != "none" else None,
            "theme_applied": True,
            "highlight_enabled": parsed_task.get("highlight_entity") is not None,
            "is_multi_dimensional": symbol_by != "none" and color_by != "none"
        }
        
        # CRITICAL FIX: Add multiple columns info for "different boxplots/histograms"
        if y_axis == "multiple_u_values" and 'multiple_columns' in locals():
            plan["multiple_columns"] = multiple_columns
            plan["is_multiple_plots"] = True
            print(f"🎨 PLAN DEBUG: Added multiple columns to plan: {multiple_columns}")
        
        # CRITICAL FIX: Add multiple U-value columns info for multi-series scatter plots
        if 'multiple_u_value_columns' in locals():
            plan["multiple_u_value_columns"] = multiple_u_value_columns
            plan["is_multi_series_scatter"] = True
            print(f"🎨 PLAN DEBUG: Added multiple U-value columns to plan: {multiple_u_value_columns}")

        print(f"🎨 PLAN DEBUG: Generated plan: {plan}")
        return {"parsed_plans": [plan]}

    def _generate_plotly_code(self, state: VisualizationSubgraphState) -> dict:
        """LLM-based Plotly code generation with intelligent chart selection"""
        if not state.parsed_plans or state.dataframe is None or state.dataframe.empty:
            return {"error_info": "Missing parsed_plans or dataframe."}

        plan = state.parsed_plans[0]
        df = state.dataframe
        
        print(f"🎨 CODE DEBUG: Plan: {plan}")
        print(f"🎨 CODE DEBUG: DataFrame shape: {df.shape}")
        print(f"🎨 CODE DEBUG: DataFrame columns: {list(df.columns)}")

        # Prepare comprehensive data information for the LLM
        column_info = {
            "columns": list(df.columns),
            "dtypes": {col: str(df[col].dtype) for col in df.columns},
            "sample_data": df.head(3).to_dict(orient="records") if not df.empty else [],
            "data_size": f"{df.shape[0]} rows × {df.shape[1]} columns",
            "unique_values": {}
        }
        
        # Get unique values for categorical columns
        for col in df.columns:
            if df[col].dtype == 'object' or df[col].nunique() <= 20:
                column_info["unique_values"][col] = list(df[col].unique())

        # Determine color mapping strategy
        color_col = plan.get("color")
        plot_type = plan.get("plot_type", "bar")
        
        color_map = {}
        if color_col and color_col in df.columns:
            unique_values = df[color_col].unique()
            print(f"🎨 CODE DEBUG: Color column '{color_col}' has values: {list(unique_values)}")
            
            if color_col == "scenario":
                # Use scenario colors
                for val in unique_values:
                    color_map[val] = THEME_COLORS["scenario_colors"].get(val, THEME_COLORS["primary_gradient"][0])
                    
            elif color_col == "year":
                # Use time series colors
                for i, val in enumerate(sorted(unique_values)):
                    color_map[val] = THEME_COLORS["time_series_colors"][i % len(THEME_COLORS["time_series_colors"])]
                    
            elif color_col == "metric":
                # Use distinct colors for metrics
                metric_colors = {
                    "heat": "#FF6B6B",
                    "iod": "#4ECDC4", 
                    "heating": "#FF6B6B",
                    "IOD": "#4ECDC4"
                }
                for val in unique_values:
                    color_map[val] = metric_colors.get(val.lower(), THEME_COLORS["primary_gradient"][0])
            
            print(f"🎨 CODE DEBUG: Color mapping: {color_map}")

        # Analyze conversation history for context
        conversation_context = self._analyze_conversation_history(state.conversation_history, state.task)
        
        # Convert color_map to safe string representation
        color_map_str = str(color_map) if color_map else "None"
        
        # Convert column_info elements to safe string representations
        columns_str = repr(column_info['columns'])
        dtypes_str = repr(column_info['dtypes'])
        data_size_str = str(column_info['data_size'])
        sample_data_str = repr(column_info['sample_data'])  # Use repr for complex data
        unique_values_str = repr(column_info['unique_values'])  # Use repr for complex data
        shape_str = str(df.shape)
        shape_rows = df.shape[0]
        
        # Convert plan and other variables to safe string representations
        plot_type_str = str(plot_type)
        plot_type_upper_str = str(plot_type.upper())
        plan_title_str = str(plan.get('title', 'Data Visualization'))
        plan_x_str = str(plan.get('x', 'auto'))
        plan_x_label_str = str(plan.get('x_label', ''))
        plan_y_str = str(plan.get('y', 'auto'))
        plan_y_label_str = str(plan.get('y_label', ''))
        color_col_str = str(color_col or 'auto')
        symbol_col_str = str(plan.get('symbol') or 'none')
        is_multi_dimensional_str = str(plan.get('is_multi_dimensional', False))
        conversation_context_str = repr(conversation_context)  # Use repr for complex content
        state_task_str = repr(state.task)  # Use repr to be safe
        
        # Add missing year context variables
        year_context = plan.get('year_context', 2020)
        year_context_str = str(year_context) if year_context else "2020"
        year_context_or_2020 = year_context if year_context else 2020
        mentioned_years = plan.get('years', [2020])
        is_multi_year_request = len(mentioned_years) > 1 if mentioned_years else False
        
        # Handle multiple columns information
        multiple_columns_str = str(plan.get('multiple_columns', [])) if plan.get('is_multiple_plots') else "None"
        is_multiple_plots_str = str(plan.get('is_multiple_plots', False))
        
        # Handle multi-series scatter plot information
        multiple_u_value_columns_str = str(plan.get('multiple_u_value_columns', [])) if plan.get('is_multi_series_scatter') else "None"
        is_multi_series_scatter_str = str(plan.get('is_multi_series_scatter', False))
        
        # Create enhanced context-aware LLM prompt
        llm_prompt = PromptManager.GENERATE_PLOTLY_CODE.format(
            task=state_task_str,
            state_task_str=state_task_str,
            conversation_context_str=conversation_context_str,
            shape_str=shape_str,
            columns_str=columns_str,
            dtypes_str=dtypes_str,
            data_size_str=data_size_str,
            sample_data_str=sample_data_str,
            unique_values_str=unique_values_str,
            shape_rows=shape_rows,
            year_context=year_context_str,
            year_context_or_2020=year_context_or_2020,
            is_multi_year_request=is_multi_year_request,
            mentioned_years=mentioned_years,
            plot_type=plot_type_str,
            plot_type_str=plot_type_str,
            plot_type_upper=plot_type_upper_str,
            plot_type_upper_str=plot_type_upper_str,
            plan_title=plan_title_str,
            plan_title_str=plan_title_str,
            plan_x=plan_x_str,
            plan_x_str=plan_x_str,
            plan_x_label=plan_x_label_str,
            plan_x_label_str=plan_x_label_str,
            plan_y=plan_y_str,
            plan_y_str=plan_y_str,
            plan_y_label=plan_y_label_str,
            plan_y_label_str=plan_y_label_str,
            color_col=color_col_str,
            color_col_str=color_col_str,
            symbol_col=symbol_col_str,
            symbol_col_str=symbol_col_str,
            is_multi_dimensional=is_multi_dimensional_str,
            is_multi_dimensional_str=is_multi_dimensional_str,
            conversation_context=conversation_context_str,
            state_task=state_task_str,
            multiple_columns=multiple_columns_str,
            multiple_columns_str=multiple_columns_str,
            is_multiple_plots=is_multiple_plots_str,
            is_multiple_plots_str=is_multiple_plots_str,
            multiple_u_value_columns=multiple_u_value_columns_str,
            multiple_u_value_columns_str=multiple_u_value_columns_str,
            is_multi_series_scatter=is_multi_series_scatter_str,
            is_multi_series_scatter_str=is_multi_series_scatter_str,
            color_map_str=color_map_str,
            THEME_COLORS=THEME_COLORS,
            color_map=color_map
        )

        try:
            # Generate code using LLM
            response = self.model.invoke([{"role": "user", "content": llm_prompt}])
            generated_code = response.content.strip()
            
            # Clean the response
            if generated_code.startswith("```python"):
                generated_code = generated_code[9:].strip()
            elif generated_code.startswith("```"):
                generated_code = generated_code[3:].strip()
            if generated_code.endswith("```"):
                generated_code = generated_code[:-3].strip()
            
            # Post-process: Replace pandas-specific operations with numpy for better compatibility
            generated_code = generated_code.replace('pd.unique(', 'np.unique(')
            generated_code = generated_code.replace('pd.concat(', 'np.concatenate(')
            generated_code = generated_code.replace('pd.Series(', 'np.array(')
            
            print(f"🎨 CODE LLM DEBUG: Generated code length: {len(generated_code)}")
            print(f"🎨 CODE LLM DEBUG: First 300 chars: {generated_code[:300]}...")
            
            return {"plotly_code": generated_code}
            
        except Exception as e:
            print(f"❌ CODE LLM ERROR: {e}")
            # Fallback to a simple template - use safe string conversion
            fallback_plot_type = str(plot_type)
            fallback_x = str(plan.get('x', df.columns[0] if len(df.columns) > 0 else 'auto'))
            fallback_y = str(plan.get('y', df.columns[-1] if len(df.columns) > 0 else 'auto'))
            fallback_title = str(plan.get('title', 'Data Visualization'))
            
            fallback_code = f"""
import plotly.express as px
import plotly.graph_objects as go

# Fallback visualization with building_id hover data
hover_data = ['building_id'] if 'building_id' in df.columns else []
fig = px.{fallback_plot_type}(df, 
    x='{fallback_x}', 
    y='{fallback_y}', 
    hover_data=hover_data,
    title='{fallback_title}'
)

# Apply basic theming
fig.update_layout(
    plot_bgcolor='#FAFBFC',
    paper_bgcolor='#FAFBFC',
    font=dict(color='#2C3E50'),
    title=dict(x=0.5),
    height=600, width=900
)
"""
            return {"plotly_code": fallback_code}

    def _try_render_with_debugger(self, state: VisualizationSubgraphState) -> dict:
        """Enhanced rendering with progressive retry logic and LLM debugging"""
        if not state.plotly_code and (state.dataframe is None or state.dataframe.empty):
            return {"error_info": "Missing plotly_code AND dataframe."}

        parsed_plan = state.parsed_plans[0] if state.parsed_plans else {}
        df = state.dataframe.copy()
        
        # Set up clean global variables
        global_vars = {
            "df": df,
            "px": px,
            "go": go,
            "pd": pd,
            "np": np,
            "make_subplots": make_subplots,  # Add this for subplot support
            "THEME_COLORS": THEME_COLORS,
            "get_theme_config": get_theme_config,
            "theme_config": get_theme_config()
        }

        # STEP 1: Try original code first
        original_code = state.plotly_code
        print(f"🎨 STEP 1: Trying original code...")
        
        # CRITICAL DEBUG: Show what DataFrame is actually available to Plotly
        df = state.dataframe
        print(f"🎯 PLOTLY INPUT DEBUG: df.shape = {df.shape}")
        print(f"🎯 PLOTLY INPUT DEBUG: df.columns = {list(df.columns)}")
        if 'metric' in df.columns:
            print(f"🎯 PLOTLY INPUT DEBUG: available metrics = {df['metric'].unique()}")
            print(f"🎯 PLOTLY INPUT DEBUG: rows per metric = {df['metric'].value_counts().to_dict()}")
        print(f"🎯 PLOTLY INPUT DEBUG: sample data:")
        print(df.head(10))
        print(f"🎯 PLOTLY INPUT DEBUG: data types = {df.dtypes.to_dict()}")
        
        original_error = None  # Initialize variable
        try:
            exec(original_code, global_vars)
            fig = global_vars.get("fig")
            if fig is not None:
                print("✅ SUCCESS: Original code worked!")
                print(f"🎨 FINAL PLOTLY CODE DEBUG:\n{'-'*60}\n{original_code}\n{'-'*60}")
                # CRITICAL: Return the MODIFIED dataframe from the execution context
                # This ensures that any calculations (like pct_change) are reflected in the table
                modified_df = global_vars.get("df")
                if modified_df is None:
                    modified_df = state.dataframe if state.dataframe is not None else pd.DataFrame()
                    
                print(f"🔍 FINAL DATAFRAME DEBUG: Returning dataframe with shape {modified_df.shape if hasattr(modified_df, 'shape') else 'N/A'}")
                return {"success": True, "fig": fig, "plotly_code": original_code, "dataframe": modified_df}
        except Exception as e:
            original_error = e
            print(f"❌ STEP 1 FAILED: {original_error}")

        # STEP 2: Try with indentation cleaning
        print(f"🎨 STEP 2: Trying with indentation cleaning...")
        
        lines = original_code.split('\n')
        clean_lines = []

        # Find minimum indentation (excluding empty lines and imports)
        non_empty_lines = [line for line in lines if line.strip() and not line.strip().startswith(('import', 'from'))]
        if non_empty_lines:
            min_indent = min(len(line) - len(line.lstrip()) for line in non_empty_lines if line.strip())
        else:
            min_indent = 0
        
        for line in lines:
            stripped = line.strip()
            
            # Skip empty lines and import lines
            if not stripped or stripped.startswith(('import', 'from')):
                continue
            
            # Preserve relative indentation by removing only the minimum indent
            if len(line) - len(line.lstrip()) >= min_indent:
                clean_line = line[min_indent:]  # Remove minimum indent, preserve relative
            else:
                clean_line = line.lstrip()  # Fallback: just left strip
                
            clean_lines.append(clean_line)
        
        # Add clean imports and code
        cleaned_code = "import plotly.express as px\nimport plotly.graph_objects as go\nimport pandas as pd\n\n"
        cleaned_code += '\n'.join(clean_lines)
        
        try:
            exec(cleaned_code, global_vars)
            fig = global_vars.get("fig")
            if fig is not None:
                print("✅ SUCCESS: Cleaned code worked!")
                print(f"🎨 FINAL PLOTLY CODE DEBUG:\n{'-'*60}\n{cleaned_code}\n{'-'*60}")
                # CRITICAL: Always include dataframe for table format
                dataframe = state.dataframe if state.dataframe is not None else pd.DataFrame()
                return {"success": True, "fig": fig, "plotly_code": cleaned_code, "dataframe": dataframe}
        except Exception as clean_error:
            print(f"❌ STEP 2 FAILED: {clean_error}")

        # STEP 3: LLM-based retry (up to 3 attempts)
        print(f"🎨 STEP 3: Starting LLM-based retry logic...")
        
        MAX_LLM_RETRIES = 3
        current_code = cleaned_code
        current_error = clean_error if 'clean_error' in locals() else original_error
        
        for attempt in range(1, MAX_LLM_RETRIES + 1):
            print(f"🎨 LLM RETRY {attempt}/{MAX_LLM_RETRIES}")
            
            try:
                # Prepare data information for LLM
                column_info = {
                    "columns": list(df.columns),
                    "dtypes": {col: str(df[col].dtype) for col in df.columns},
                    "sample_data": df.head(3).to_dict(orient="records") if not df.empty else [],
                    "data_size": f"{df.shape[0]} rows × {df.shape[1]} columns"
                }
                
                # Convert to safe strings for debugging
                debug_task_str = str(state.task)
                debug_error_str = str(current_error)
                debug_code_str = str(current_code)
                debug_shape_str = str(df.shape)
                debug_columns_str = repr(column_info['columns'])
                debug_dtypes_str = repr(column_info['dtypes'])
                debug_data_size_str = str(column_info['data_size'])
                debug_sample_str = repr(column_info['sample_data'])  # Use repr for complex data
                debug_rows = df.shape[0]
                
                debug_prompt = PromptManager.DEBUG_VISUALIZATION.format(
                    debug_task_str=debug_task_str,
                    debug_error_str=debug_error_str,
                    debug_code_str=debug_code_str,
                    debug_shape_str=debug_shape_str,
                    debug_columns_str=debug_columns_str,
                    debug_dtypes_str=debug_dtypes_str,
                    debug_data_size_str=debug_data_size_str,
                    debug_sample_str=debug_sample_str,
                    debug_rows=debug_rows
                )

                response = self.model.invoke([{"role": "user", "content": debug_prompt}])
                fixed_code = response.content.strip()
                
                # Clean the response
                if fixed_code.startswith("```python"):
                    fixed_code = fixed_code[9:].strip()
                if fixed_code.endswith("```"):
                    fixed_code = fixed_code[:-3].strip()
                
                print(f"🎨 LLM RETRY {attempt}: Generated fixed code (first 200 chars):\n{fixed_code[:200]}...")
                
                # Try the fixed code
                exec(fixed_code, global_vars)
                fig = global_vars.get("fig")
                
                if fig is not None:
                    print(f"✅ SUCCESS: LLM retry {attempt} worked!")
                    print(f"🎨 FINAL PLOTLY CODE DEBUG:\n{'-'*60}\n{fixed_code}\n{'-'*60}")
                    # Update state with working code for future reference
                    state.plotly_code = fixed_code
                    # CRITICAL: Always include dataframe for table format
                    dataframe = state.dataframe if state.dataframe is not None else pd.DataFrame()
                    return {"success": True, "fig": fig, "plotly_code": fixed_code, "dataframe": dataframe}
                else:
                    raise ValueError("LLM fixed code did not produce a 'fig' object")
                    
            except Exception as retry_error:
                print(f"❌ LLM RETRY {attempt} FAILED: {retry_error}")
                current_code = fixed_code if 'fixed_code' in locals() else current_code
                current_error = str(retry_error)
                
                if attempt == MAX_LLM_RETRIES:
                    print(f"❌ All {MAX_LLM_RETRIES} LLM retries exhausted")
                    break

        # STEP 4: Final fallback - simple visualization
        print(f"🎨 STEP 4: Creating simple fallback visualization...")
        try:
            parsed_task = state.parsed_task
            numeric_cols = [col for col, dtype in state.column_types.items() if "numeric" in dtype]
            
            if numeric_cols and not df.empty:
                y_col = numeric_cols[0]
                x_col = df.columns[0]
                
                hover_data = ['building_id'] if 'building_id' in df.columns else []
                fig = px.bar(df, x=x_col, y=y_col, 
                           hover_data=hover_data,
                           title=parsed_task.get("plot_title", "Data Visualization"))
                
                # Apply basic theming
                fig.update_layout(
                    plot_bgcolor=THEME_COLORS["background"],
                    paper_bgcolor=THEME_COLORS["background"],
                    font=dict(color=THEME_COLORS["text_primary"]),
                    title=dict(x=0.5),
                    height=600, width=900
                )
                
                print("✅ SUCCESS: Fallback visualization created!")
                fallback_code = f"""
import plotly.express as px
import pandas as pd

fig = px.scatter(df, x='x', y='y', title='Fallback Visualization')
"""
                # CRITICAL: Always include dataframe for table format
                dataframe = state.dataframe if state.dataframe is not None else pd.DataFrame()
                return {"success": True, "fig": fig, "plotly_code": fallback_code.strip(), "dataframe": dataframe}
                
        except Exception as fallback_error:
            print(f"❌ FALLBACK ERROR: {fallback_error}")

        # Final failure
        return {
            "error_info": f"Failed to generate visualization after all retry attempts. Last error: {str(current_error)}",
            "raw_code": current_code
        }

    def _format_data_with_tools(self, state: VisualizationSubgraphState) -> dict:
        """
        Smart Data Format Agent - Uses bound tools to transform data for visualization requirements.
        This prevents LLM from generating dummy data by ensuring proper data structure before code generation.
        """
        print("🔧 DATA FORMAT AGENT: Starting data transformation")
        
        if state.dataframe is None or state.dataframe.empty:
            print("⚠️ DATA FORMAT AGENT: No data to format")
            return {"dataframe": state.dataframe}
        
        df = state.dataframe.copy()
        task = state.parsed_task
        
        # Determine if this is a time series visualization request
        is_time_series = (
            task.get("graph_type") == "line" or
            "time series" in state.task.lower() or
            "over time" in state.task.lower() or
            "trend" in state.task.lower() or
            (task.get("x_axis") == "year" or task.get("x_axis") == "auto")
        )
        
        # Check if we need wide-to-long transformation for time series
        has_time_columns = any(
            col for col in df.columns 
            if '_' in col and any(year in col for year in ['2020', '2025', '2030', '2040', '2050', '2060', '2070', '2080'])
        )
        
        # Check if this is a histogram request - histograms don't need time series conversion
        is_histogram = task.get("graph_type") == "histogram"
        
        if is_time_series and has_time_columns and not is_histogram:
            print("🔄 DATA FORMAT AGENT: Detected time series request with wide format data")
            
            # Determine target metric from task
            target_metric = "heating"
            if any(word in state.task.lower() for word in ["iod", "indoor", "outdoor"]):
                target_metric = "iod"
            elif "targets" in task and task["targets"]:
                target_metric = task["targets"][0]
            
            print(f"🎯 DATA FORMAT AGENT: Converting to long format for metric: {target_metric}")
            
            # Use bound tool to convert wide to long format
            try:
                df = wide_to_long_time_series.invoke({
                    "df": df, 
                    "target_metric": target_metric
                })
                
                # Add linear interpolation only for line graphs/time series visualizations
                graph_type = task.get("graph_type", "").lower()
                needs_interpolation = graph_type in ["line", "line_chart", "time_series"] or "line" in state.task.lower()
                
                if not df.empty and 'year' in df.columns and 'value' in df.columns and needs_interpolation:
                    print("📈 DATA FORMAT AGENT: Adding linear interpolation for line/time series visualization")
                    df = interpolate_time_series_linear.invoke({
                        "df": df, 
                        "method": "linear"
                    })
                elif not df.empty and 'year' in df.columns and 'value' in df.columns:
                    print("📊 DATA FORMAT AGENT: Skipping interpolation - not a line graph")
                    
            except Exception as e:
                print(f"❌ DATA FORMAT AGENT: Transformation failed: {e}")
                # Keep original data if transformation fails
        elif is_histogram:
            print("📊 DATA FORMAT AGENT: Histogram detected - keeping original wide format for distribution analysis")
        
        # Check if district-level aggregation is needed
        explicit_district_request = (
            "district" in state.task.lower() or 
            "whole district" in state.task.lower() or
            state.parsed_task.get("aggregation_mode") == "time_series_mean" or
            "district mean" in state.task.lower() or
            "taking the district mean" in state.task.lower()
        )
        
        # UNIVERSAL SMART THRESHOLD DETECTION: Auto-aggregate large datasets for better visualization
        is_large_dataset = df.shape[0] > 5000
        has_scenarios = 'scenario' in df.columns and len(df['scenario'].unique()) >= 1  # Include single scenarios too
        has_multiple_years = 'year' in df.columns and len(df['year'].unique()) > 5
        is_scatter_or_line = state.parsed_task.get("graph_type", "").lower() in ["scatter", "line"]
        
        # Check if this is a single-year scenario comparison (should NOT be aggregated)
        is_single_year_scenario_comparison = (
            state.parsed_task.get("aggregation_mode") == "none" and
            state.parsed_task.get("compare_scenarios") and 
            len(state.parsed_task.get("years", [])) == 1
        )
        
        # UNIVERSAL LOGIC: Trigger aggregation for large multi-year datasets, but NOT for single-year scenarios
        smart_aggregation_needed = (
            (is_large_dataset and has_multiple_years and is_scatter_or_line) or 
            (is_large_dataset and has_scenarios and len(df['scenario'].unique()) > 1 and is_scatter_or_line)
        ) and not is_single_year_scenario_comparison
        
        # CRITICAL FIX: Check if data is already in time series format (long format)
        is_already_time_series_format = (
            'year' in df.columns and 
            'metric' in df.columns and 
            'scenario' in df.columns and 
            'value' in df.columns and
            len(df.columns) == 4  # Exactly the format we want
        )
        
        needs_district_agg = explicit_district_request or smart_aggregation_needed
        
        # OVERRIDE: Don't apply district aggregation if data is already in correct format
        if is_already_time_series_format:
            needs_district_agg = False
            print("🏢 DATA FORMAT AGENT: ✅ Data already in time series format - skipping district aggregation")
        
        print(f"🏢 DATA FORMAT AGENT DEBUG: aggregation_mode = {state.parsed_task.get('aggregation_mode')}")
        print(f"🏢 DATA FORMAT AGENT DEBUG: explicit_district_request = {explicit_district_request}")  
        print(f"🏢 DATA FORMAT AGENT DEBUG: is_single_year_scenario_comparison = {is_single_year_scenario_comparison}")
        print(f"🏢 DATA FORMAT AGENT DEBUG: smart_aggregation_needed = {smart_aggregation_needed}")
        print(f"🏢 DATA FORMAT AGENT DEBUG: is_already_time_series_format = {is_already_time_series_format}")
        print(f"🏢 DATA FORMAT AGENT DEBUG: dataset_size = {df.shape[0]}, scenarios = {len(df['scenario'].unique()) if 'scenario' in df.columns else 0}, years = {len(df['year'].unique()) if 'year' in df.columns else 0}")
        print(f"🏢 DATA FORMAT AGENT DEBUG: final needs_district_agg = {needs_district_agg}")
        
        if needs_district_agg:
            print("🏢 DATA FORMAT AGENT: Applying district-level aggregation")
            print(f"🏢 BEFORE DISTRICT AGG: shape={df.shape}, columns={list(df.columns)}")
            print(f"🏢 BEFORE DISTRICT AGG: sample data:")
            print(df.head())
            try:
                df = aggregate_district_data_tool.invoke({
                    "df": df,
                    "aggregation_level": "district_mean"
                })
                print(f"🏢 AFTER DISTRICT AGG: shape={df.shape}, columns={list(df.columns)}")
                print(f"🏢 AFTER DISTRICT AGG: sample data:")
                print(df.head())
            except Exception as e:
                print(f"❌ DATA FORMAT AGENT: District aggregation failed: {e}")
                print(f"❌ KEEPING ORIGINAL DATA: shape={df.shape}, columns={list(df.columns)}")
        
        print(f"✅ DATA FORMAT AGENT: Final data shape: {df.shape}")
        print(f"📊 DATA FORMAT AGENT: Final columns: {list(df.columns)}")
        print(f"📊 DATA FORMAT AGENT: Final sample data:")
        print(df.head())
        
        return {"dataframe": df}

    def _build_graph(self):
        """Build the enhanced visualization graph"""
        builder = StateGraph(VisualizationSubgraphState)
        
        # Add all nodes
        builder.add_node("parse_visualization_task", self._parse_visualization_task)
        builder.add_node("get_prediction_data", self._get_prediction_data)
        builder.add_node("decide_data_source", self._decide_data_source)
        builder.add_node("format_data_with_tools", self._format_data_with_tools)  # NEW: Data transformation agent
        builder.add_node("infer_column_types", self._infer_column_types)
        builder.add_node("build_visualization_plans", self._build_visualization_plans)
        builder.add_node("generate_plotly_code", self._generate_plotly_code)
        builder.add_node("try_render_with_debugger", self._try_render_with_debugger)

        # Set entry point and edges
        builder.set_entry_point("parse_visualization_task")
        builder.add_edge("parse_visualization_task", "get_prediction_data")
        builder.add_edge("get_prediction_data", "decide_data_source")
        builder.add_edge("decide_data_source", "format_data_with_tools")  # NEW: Route to data formatting
        builder.add_edge("format_data_with_tools", "infer_column_types")  # NEW: Format before type inference
        builder.add_edge("infer_column_types", "build_visualization_plans")
        builder.add_edge("build_visualization_plans", "generate_plotly_code")
        builder.add_edge("generate_plotly_code", "try_render_with_debugger")
        builder.add_edge("try_render_with_debugger", END)

        return builder.compile()
    
    def _analyze_conversation_history(self, conversation_history: list, current_query: str) -> str:
        """
        Analyze conversation history to understand the original user intent
        and provide context for better visualization decisions.
        """
        if not conversation_history:
            return "No previous conversation context available."
        
        # Look for key patterns in recent conversation
        analysis_parts = []
        analysis_parts.append("**CONVERSATION CONTEXT:**")
        
        # Extract relevant previous queries (last 3-5 interactions)
        recent_history = conversation_history[-6:] if len(conversation_history) > 6 else conversation_history
        
        # Look for original simulation/prediction requests
        simulation_requests = []
        comparison_intent = []
        
        for msg in recent_history:
            if isinstance(msg, dict):
                content = msg.get('content', '').lower()
                role = msg.get('role', '')
                
                if role == 'user':
                    # Detect simulation requests
                    if any(keyword in content for keyword in [
                        'simulate', 'predict', 'different', 'setpoint', 'heating', 
                        'modification', 'scenario', 'temperature', 'insulation'
                    ]):
                        simulation_requests.append(content[:200])
                    
                    # Detect comparison intent
                    if any(keyword in content for keyword in [
                        'compare', 'difference', 'baseline vs', 'plot them', 
                        'visualize', 'chart', 'boxplot', 'histogram'
                    ]):
                        comparison_intent.append(content[:200])
        
        # Build context analysis
        if simulation_requests:
            analysis_parts.append("**ORIGINAL SIMULATION REQUEST:**")
            for req in simulation_requests[-2:]:  # Last 2 simulation requests
                analysis_parts.append(f"- \"{req}\"")
            
            # Detect multiple scenario patterns
            if any(word in ' '.join(simulation_requests) for word in [
                'different', 'setpoint', 'temperature', 'modification', 'scenario'
            ]):
                analysis_parts.append("**ANALYSIS PURPOSE**: Multi-scenario comparison (different conditions/setpoints)")
                analysis_parts.append("**VISUALIZATION INTENT**: Compare performance across different scenarios")
                analysis_parts.append("**RECOMMENDED APPROACH**: Use scenarios on X-axis for comparison")
        
        if comparison_intent:
            analysis_parts.append("**VISUALIZATION REQUEST:**")
            for intent in comparison_intent[-1:]:  # Most recent visualization request
                analysis_parts.append(f"- \"{intent}\"")
        
        # Determine the analysis type
        current_lower = current_query.lower()
        if any(word in current_lower for word in ['plot', 'chart', 'visualize', 'boxplot', 'histogram']):
            analysis_parts.append("**CURRENT REQUEST TYPE**: Visualization of previous analysis results")
            analysis_parts.append("**KEY INSIGHT**: User wants to visualize data they already generated")
        
        return '\n'.join(analysis_parts) if analysis_parts else "No significant context patterns detected."
    
    def _enhance_unit_id_display(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Enhance unit ID display to show zone information when applicable.
        Format: 0_0_0_2_res -> "0_0_0_2_res (Zone 2, Bldg 0_0)"
        """
        if df is None or df.empty or 'unit_id' not in df.columns:
            return df
        
        enhanced_df = df.copy()
        
        def format_unit_id(unit_id):
            if isinstance(unit_id, str) and '_' in unit_id:
                parts = unit_id.split('_')
                if len(parts) >= 4:
                    # Extract building and zone info: building_floor_zone_type
                    building_id = f"{parts[0]}_{parts[1]}"
                    zone_info = parts[3] if len(parts) > 3 else parts[2]
                    zone_type = parts[4] if len(parts) > 4 else ""
                    
                    zone_display = f"Zone {zone_info}"
                    if zone_type and zone_type != 'res':
                        zone_display += f" ({zone_type})"
                    
                    return f"{unit_id}<br><small class='text-gray-500'>🏢 {zone_display}, Bldg {building_id}</small>"
            return unit_id
        
        enhanced_df['unit_id'] = enhanced_df['unit_id'].apply(format_unit_id)
        return enhanced_df

    def _rename_columns_for_display(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Rename column names for display purposes only.
        Changes format from "2020_HEAT" to "2020 Q<sub>heating</sub>" and "2020_IOD" to "2020 IOD"
        """
        if df is None or df.empty:
            return df
        
        display_df = df.copy()
        
        # Create a mapping for column name changes
        column_mapping = {}
        for col in display_df.columns:
            if isinstance(col, str):
                # Handle year_metric format (e.g., "2020_HEAT" -> "2020 Q<sub>heating</sub>")
                if '_HEAT' in col.upper() or '_heat' in col:
                    year_part = col.split('_')[0]
                    new_col = f"{year_part} Q<sub>heating</sub>"
                    column_mapping[col] = new_col
                elif '_IOD' in col.upper() or '_iod' in col:
                    year_part = col.split('_')[0]
                    new_col = f"{year_part} IOD"
                    column_mapping[col] = new_col
        
        # Apply the column renaming
        if column_mapping:
            display_df = display_df.rename(columns=column_mapping)
        
        return display_df

    def _format_numeric_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Format numeric columns to 2 decimal places for display in HTML tables.
        This preserves the original data but formats it for better display.
        """
        if df is None or df.empty:
            return df
        
        display_df = df.copy()
        
        # Format numeric columns to 2 decimal places
        for col in display_df.columns:
            if display_df[col].dtype in ['float64', 'float32', 'int64', 'int32']:
                # Only format if it's a numeric column and has decimal values
                if display_df[col].dtype in ['float64', 'float32'] or (display_df[col] % 1 != 0).any():
                    display_df[col] = display_df[col].apply(lambda x: f"{x:.2f}" if pd.notna(x) else x)
        
        return display_df

    def _format_as_teal_table(self, df: pd.DataFrame, title: str = "Data Results") -> str:
        """Format DataFrame as HTML table with teal styling matching the prediction tool"""
        rows = len(df) if df is not None else 0
        cols = len(df.columns) if df is not None and hasattr(df, 'columns') else 0
        
        if df is None or df.empty:
            table_html = '<div class="p-4 text-gray-500 text-center">No data to display</div>'
        else:
            # Enhance unit ID display for zone-level data
            display_df = self._enhance_unit_id_display(df)
            # Rename columns for display and format numeric columns to 2 decimal places
            display_df = self._rename_columns_for_display(display_df)
            display_df = self._format_numeric_columns(display_df)
            table_html = display_df.to_html(
                classes="df-table",
                index=False,
                border=0,
                escape=False
            )
        
        # Convert to safe strings for f-string
        title_safe = html.escape(title)
        rows_formatted = f"{rows:,}" if isinstance(rows, int) else str(rows)
        cols_safe = str(cols)
        table_html_safe = str(table_html)
        
        return f"""
        <div class="teal-table-container mb-6">
            <div class="table-header">
                <h3 class="table-title">{title_safe}</h3>
                <span class="table-info">{rows_formatted} rows × {cols_safe} columns</span>
            </div>
            <div class="df-scroll-teal" style="padding: 1.5rem;">
                {table_html_safe}
            </div>
        </div>
        """
    
    def _format_as_separate_tables(self, df: pd.DataFrame, title: str = "Data Results") -> str:
        """Format DataFrame as separate HTML tables for baseline and modified scenarios"""
        if df is None or df.empty:
            return self._format_as_teal_table(df, title)
        
        # Check if we have scenario column to split by
        if 'scenario' not in df.columns:
            return self._format_as_teal_table(df, title)
        
        html_blocks = []
        
        # Split by scenario and create separate tables
        scenarios = df['scenario'].unique()
        for scenario in scenarios:
            scenario_df = df[df['scenario'] == scenario].copy()
            
            # Remove scenario and data_source columns from display (they're redundant now)
            display_df = scenario_df.drop(columns=['scenario', 'data_source'], errors='ignore')
            
            # Create table for this scenario
            scenario_title = f"{scenario} Data"
            html_blocks.append(self._format_as_teal_table(display_df, scenario_title))
        
        return ''.join(html_blocks)

    def run(self, user_query: str, use_cached_data: bool = False, conversation_history: list = None):
        """Enhanced run method with conversation context and comprehensive theming"""
        print(f"🎨 VIZ MAIN: Starting visualization for query: {user_query}")
        print(f"🎨 VIZ MAIN: use_cached_data parameter: {use_cached_data}")
        
        # Store conversation history for context analysis
        if conversation_history is None:
            conversation_history = []
        print(f"🎨 VIZ MAIN: Conversation history length: {len(conversation_history)}")
        
        # Check if this is a simple data display query that should return table format
        simple_display_patterns = [
            "show", "display", "what is", "what are", "give me", "can you show",
            "tell me", "list", "output", "return"
        ]
        complex_viz_patterns = [
            "chart", "graph", "plot", "visualize", "create", "generate", "draw", 
            "bar chart", "line chart", "scatter", "histogram"
        ]
        
        query_lower = user_query.lower()
        is_simple_display = any(pattern in query_lower for pattern in simple_display_patterns)
        is_complex_viz = any(pattern in query_lower for pattern in complex_viz_patterns)
        
        # For simple data display queries (like "show 2040's heat"), return table format
        if is_simple_display and not is_complex_viz:
            print(f"🎨 VIZ MAIN: Detected simple data display query - returning table format")
            try:
                # Create a proper VisualizationSubgraphState for data extraction
                temp_state = VisualizationSubgraphState(
                    task=user_query, 
                    use_cached_data=use_cached_data,
                    conversation_history=conversation_history
                )
                
                # Get the data using the full visualization pipeline but return as table
                result = self.visualization_graph.invoke(temp_state)
                
                # Check if we have data to display as table
                if "sql_data" in result and isinstance(result["sql_data"], pd.DataFrame):
                    df = result["sql_data"]
                    if not df.empty:
                        print(f"🎨 VIZ MAIN: Successfully extracted {len(df)} rows for table format")
                        return self._format_as_separate_tables(df, f"Data Results: {user_query}")
                    
            except Exception as e:
                print(f"🎨 VIZ MAIN: Table format failed, falling back to chart: {e}")
        
        # For complex visualization queries or fallback, generate chart
        viz_state = VisualizationSubgraphState(
            task=user_query, 
            use_cached_data=use_cached_data,
            conversation_history=conversation_history
        )
        
        try:
            result = self.visualization_graph.invoke(viz_state)
            
            if "fig" in result and result["fig"] is not None:
                fig = result["fig"]
                plotly_code = result.get("plotly_code", "# Plotly code not available")
                print("✅ VIZ SUCCESS: Visualization generated successfully!")
                print(f"🔍 VIZ DEBUG: Returning dict with fig and plotly_code (code length: {len(plotly_code)} chars)")
                
                # Also return the DataFrame used for table format
                viz_dataframe = result.get("dataframe")
                
                # Fallback to graph state if not in result
                if viz_dataframe is None and hasattr(self, 'graph') and hasattr(self.graph, 'get_state'):
                    try:
                        config = {"configurable": {"thread_id": "latest"}}
                        viz_state = self.graph.get_state(config)
                        if viz_state and hasattr(viz_state, 'values') and 'dataframe' in viz_state.values:
                            viz_dataframe = viz_state.values['dataframe']
                    except:
                        pass
                
                return {"success": True, "fig": fig, "plotly_code": plotly_code, "dataframe": viz_dataframe}
            else:
                error_msg = result.get("error_info", "No visualization generated")
                print(f"❌ VIZ ERROR: {error_msg}")
                return {"error_info": error_msg}
                
        except Exception as e:
            print(f"❌ VIZ MAIN ERROR: {e}")
            import traceback
            traceback.print_exc()
            return {"error_info": f"Failed to generate visualization: {e}"}