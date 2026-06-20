# tools/map_integration_tool.py
import pandas as pd
import logging
from typing import Dict, Any, Optional
import json

class MapIntegrationTool:
    """
    Tool to integrate 3D mapping functionality with filtration and prediction results.
    Converts DataFrame results into map-compatible format and generates SQL queries for Esri map filtering.
    """
    
    def __init__(self, esri_scene_id: str = "cbf10c82aa634bc3b135698b64c2ff18"):
        self.esri_scene_id = esri_scene_id
        logging.info("MapIntegrationTool initialized successfully.")
    
    def generate_map_sql_from_dataframe(self, df: pd.DataFrame, highlight_units: Optional[list] = None) -> str:
        """
        Generate SQL query for Esri map filtering based on DataFrame results.
        
        Args:
            df: DataFrame from filtration or prediction results
            highlight_units: List of unit_ids to highlight (optional)
            
        Returns:
            SQL string for map filtering
        """
        if df is None or df.empty:
            return "1=1"  # Show all features if no data
        
        try:
            # Extract unit_ids from the DataFrame
            if 'unit_id' in df.columns:
                unit_ids = df['unit_id'].unique().tolist()
                
                # Convert unit_ids to string format for SQL
                unit_id_str = "', '".join([str(uid) for uid in unit_ids])
                
                # Basic SQL to show only filtered units
                base_sql = f"unit_id IN ('{unit_id_str}')"
                
                # If specific units should be highlighted, we can add additional logic
                if highlight_units:
                    highlight_str = "', '".join([str(uid) for uid in highlight_units])
                    # For now, just include them in the filter
                    # In a more advanced implementation, you could use different styling
                    base_sql += f" OR unit_id IN ('{highlight_str}')"
                
                return base_sql
            
            # Fallback: if no unit_id column, try building_id
            elif 'building_id' in df.columns:
                building_ids = df['building_id'].unique().tolist()
                building_id_str = "', '".join([str(bid) for bid in building_ids])
                return f"building_id IN ('{building_id_str}')"
            
            else:
                logging.warning("No unit_id or building_id column found in DataFrame")
                return "1=1"  # Show all if we can't filter
                
        except Exception as e:
            logging.error(f"Error generating map SQL: {e}")
            return "1=1"  # Fallback to show all
    
    def prepare_map_data(self, df: pd.DataFrame, format_type: str = "3d") -> Dict[str, Any]:
        """
        Prepare data for map visualization.
        
        Args:
            df: DataFrame from filtration or prediction results
            format_type: Type of visualization requested
            
        Returns:
            Dictionary with map configuration data
        """
        if df is None or df.empty:
            return {
                "has_data": False,
                "sql_query": "1=1",
                "unit_count": 0,
                "scene_id": self.esri_scene_id
            }
        
        # Generate SQL for map filtering
        sql_query = self.generate_map_sql_from_dataframe(df)
        
        # Extract summary statistics
        unit_count = len(df['unit_id'].unique()) if 'unit_id' in df.columns else len(df)
        building_count = len(df['building_id'].unique()) if 'building_id' in df.columns else 0
        
        # Identify any highlighted units (e.g., specific building mentioned in query)
        highlighted_units = self._extract_highlighted_units(df)
        
        return {
            "has_data": True,
            "sql_query": sql_query,
            "unit_count": unit_count,
            "building_count": building_count,
            "scene_id": self.esri_scene_id,
            "highlighted_units": highlighted_units,
            "format_type": format_type,
            "data_summary": self._generate_data_summary(df)
        }
    
    def _extract_highlighted_units(self, df: pd.DataFrame) -> list:
        """Extract any units that should be highlighted based on the data."""
        highlighted = []
        
        # Example: if a specific building_id appears in small quantities, highlight it
        if 'building_id' in df.columns:
            building_counts = df['building_id'].value_counts()
            # Highlight buildings with only 1-2 units (might be specifically queried)
            small_buildings = building_counts[building_counts <= 2].index.tolist()
            
            if small_buildings:
                # Get unit_ids for these buildings
                highlighted_units = df[df['building_id'].isin(small_buildings)]['unit_id'].tolist()
                highlighted.extend(highlighted_units)
        
        return highlighted
    
    def _generate_data_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate a summary of the data for display."""
        summary = {
            "total_rows": len(df),
            "columns": list(df.columns),
        }
        
        # Add specific summaries based on available columns
        if 'uWall' in df.columns:
            summary['uWall_stats'] = {
                "min": float(df['uWall'].min()),
                "max": float(df['uWall'].max()),
                "mean": float(df['uWall'].mean())
            }
        
        if 'heatingEndUse' in df.columns:
            summary['heating_stats'] = {
                "min": float(df['heatingEndUse'].min()),
                "max": float(df['heatingEndUse'].max()),
                "mean": float(df['heatingEndUse'].mean())
            }
        
        # Add prediction columns summary if available
        prediction_cols = [col for col in df.columns if '_heat' in col or '_iod' in col]
        if prediction_cols:
            summary['prediction_columns'] = prediction_cols
        
        return summary
    
    def create_map_response(self, df: pd.DataFrame, query: str = "", format_type: str = "3d") -> Dict[str, Any]:
        """
        Create a complete response for map visualization.
        
        Args:
            df: DataFrame from filtration or prediction results
            query: Original user query for context
            format_type: Requested format type
            
        Returns:
            Complete map response data
        """
        map_data = self.prepare_map_data(df, format_type)
        
        return {
            "type": "map_3d",
            "map_config": map_data,
            "original_query": query,
            "instructions": {
                "title": "3D Building Visualization",
                "description": f"Showing {map_data['unit_count']} units based on your query",
                "controls": "Use mouse to pan, zoom, and rotate the 3D view"
            }
        }