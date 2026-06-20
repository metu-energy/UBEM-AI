
import pandas as pd
import sys
import os

# Add the directory to path so we can import tools
sys.path.append('/home/icevik/Desktop/ubem-chat/flask-server/tools')
sys.path.append('/home/icevik/Desktop/ubem-chat/flask-server')

from data_mapper import DataMapper

def test_data_mapper():
    print("🧪 Testing DataMapper...")
    mapper = DataMapper()
    
    # 1. Test Prediction Registration and Retrieval
    print("\n1️⃣ Testing Prediction Data Flow")
    
    # Mock prediction result (raw_result format from prediction tool)
    baseline_df = pd.DataFrame({
        'id': [1, 2],
        '2020_heat': [100, 200],
        '2050_heat': [110, 220]
    })
    
    modified_df = pd.DataFrame({
        'id': [1, 2],
        '2020_heat': [100, 200],
        '2050_heat': [90, 180] # Reduced heating
    })
    
    raw_prediction = {
        'baseline_df': baseline_df,
        'modified_df_list': [modified_df]
    }
    
    mapper.register_tool_output("predict", raw_prediction, {"query": "test prediction"})
    
    # Test get_data_for_visualization
    viz_data = mapper.get_data_for_visualization("plot results")
    if "sql_data" in viz_data and isinstance(viz_data["sql_data"], pd.DataFrame):
        df = viz_data["sql_data"]
        print(f"✅ Visualization Data Retrieved: Shape={df.shape}")
        print(f"   Columns: {list(df.columns)}")
        print(f"   Scenarios: {df['scenario'].unique()}")
        
        if len(df) == 4: # 2 baseline + 2 modified
            print("✅ Correct number of rows (2 baseline + 2 modified)")
        else:
            print(f"❌ Incorrect number of rows: {len(df)}")
    else:
        print("❌ Failed to retrieve visualization data")

    # Test get_data_for_analysis
    analysis_data = mapper.get_data_for_analysis("analyze this")
    if isinstance(analysis_data, pd.DataFrame):
        print(f"✅ Analysis Data Retrieved: Shape={analysis_data.shape}")
        if 'scenario' in analysis_data.columns:
             print("✅ Analysis data has 'scenario' column")
        else:
             print("❌ Analysis data missing 'scenario' column")
    else:
        print("❌ Failed to retrieve analysis data")


    # 2. Test Analysis to Visualization Conversion
    print("\n2️⃣ Testing Analysis -> Visualization Conversion")
    
    # Mock correlation result
    analysis_result = {
        'correlations': {
            'pearson': {
                'significant_pairs': [
                    {'variable1': 'A', 'variable2': 'B', 'correlation': 0.9, 'significance': 'high'}
                ]
            }
        }
    }
    
    mapper.register_tool_output("analyze", analysis_result, {"type": "correlation"})
    
    # Test conversion
    viz_conversion = mapper.get_data_for_visualization("show correlation heatmap")
    if "sql_data" in viz_conversion and not viz_conversion["sql_data"].empty:
        df = viz_conversion["sql_data"]
        print(f"✅ Correlation Data Converted: Shape={df.shape}")
        print(f"   Columns: {list(df.columns)}")
        if 'Variable 1' in df.columns and 'Correlation' in df.columns:
             print("✅ Correct columns for heatmap")
        else:
             print("❌ Missing expected columns")
    else:
        print("❌ Failed to convert analysis data")

if __name__ == "__main__":
    test_data_mapper()
