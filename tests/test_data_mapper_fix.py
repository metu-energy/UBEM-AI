
import sys
import os
import pandas as pd
from unittest.mock import MagicMock

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_mapper import DataMapper

def test_data_mapper_filtered_modified_df():
    print("🧪 Testing DataMapper with filtered_modified_df...")
    
    mapper = DataMapper()
    
    # Mock a prediction state with filtered_modified_df
    mock_filtered_df = pd.DataFrame({
        'unit_id': ['u1', 'u2'],
        'building_id': ['b1', 'b2'],
        '2020_heat': [100, 200],
        '2020_iod': [1.5, 2.5]
    })
    
    mock_state = {
        'filtered_baseline_df': pd.DataFrame(), # Empty baseline for this test
        'filtered_modified_df': [mock_filtered_df], # List of DFs as expected
        'modification_results': [{'some': 'data'}] # Should be ignored
    }
    
    prediction_data = {
        'raw_result': {
            'full_prediction_state': mock_state
        }
    }
    
    # Test _format_prediction_for_analysis
    result_df = mapper._format_prediction_for_analysis(prediction_data)
    
    print(f"📊 Result DataFrame shape: {result_df.shape}")
    print(f"📊 Result DataFrame columns: {result_df.columns.tolist()}")
    print(f"📊 Result DataFrame content:\n{result_df}")
    
    # Verification
    if len(result_df) == 2:
        print("✅ SUCCESS: DataMapper correctly used filtered_modified_df (2 rows)")
    else:
        print(f"❌ FAILURE: DataMapper returned {len(result_df)} rows, expected 2")

    if 'scenario' in result_df.columns and result_df['scenario'].iloc[0] == 'Modified 1':
         print("✅ SUCCESS: Scenario column correctly added")
    else:
         print("❌ FAILURE: Scenario column missing or incorrect")

if __name__ == "__main__":
    test_data_mapper_filtered_modified_df()
