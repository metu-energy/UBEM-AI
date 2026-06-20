
import pandas as pd
import numpy as np
import sys
import os

# Add flask-server to path
sys.path.append(os.path.abspath("flask-server"))

from data_mapper import DataMapper
from app import safe_convert_numpy

def test_nan_serialization():
    print("\n--- Testing NaN Serialization (app.py) ---")
    data_with_nan = {
        "a": 1,
        "b": np.nan,
        "c": [1, np.nan, 3],
        "d": {"nested": np.nan},
        "e": float('nan')
    }
    
    serialized = safe_convert_numpy(data_with_nan)
    print(f"Original: {data_with_nan}")
    print(f"Serialized: {serialized}")
    
    assert serialized['b'] is None, "Top-level NaN not converted to None"
    assert serialized['c'][1] is None, "List NaN not converted to None"
    assert serialized['d']['nested'] is None, "Dict NaN not converted to None"
    print("✅ NaN Serialization Test Passed")

def test_data_mapper_conversion():
    print("\n--- Testing DataMapper Conversion (data_mapper.py) ---")
    mapper = DataMapper()
    
    # 1. Outliers
    outliers_result = {
        "outliers_detected": {
            "Qheating": {
                "details": [
                    {"value": 100, "unit_id": "u1"},
                    {"value": 200, "unit_id": "u2"}
                ]
            }
        }
    }
    viz_outliers = mapper.convert_analysis_to_viz(outliers_result)
    print(f"Outliers Viz Type: {viz_outliers.get('viz_type')}")
    print(f"Outliers Data Shape: {viz_outliers.get('sql_data').shape}")
    assert viz_outliers.get('viz_type') == "scatter", "Outliers viz type incorrect"
    assert not viz_outliers.get('sql_data').empty, "Outliers data empty"

    # 2. Energy Savings
    savings_result = {
        "yearly_savings": {
            "2020": {"baseline_mean": 100, "modified_mean": 90, "reduction_percentage": 10, "absolute_reduction": 10},
            "2025": {"baseline_mean": 100, "modified_mean": 80, "reduction_percentage": 20, "absolute_reduction": 20}
        }
    }
    viz_savings = mapper.convert_analysis_to_viz(savings_result)
    print(f"Savings Viz Type: {viz_savings.get('viz_type')}")
    print(f"Savings Data Shape: {viz_savings.get('sql_data').shape}")
    assert viz_savings.get('viz_type') == "bar", "Savings viz type incorrect"
    assert not viz_savings.get('sql_data').empty, "Savings data empty"

    # 3. Ranking
    ranking_result = {
        "ranking_type": "Lowest 10 Qheating",
        "results": [
            {"value": 10, "unit_id": "u1"},
            {"value": 20, "unit_id": "u2"}
        ]
    }
    viz_ranking = mapper.convert_analysis_to_viz(ranking_result)
    print(f"Ranking Viz Type: {viz_ranking.get('viz_type')}")
    print(f"Ranking Data Shape: {viz_ranking.get('sql_data').shape}")
    assert viz_ranking.get('viz_type') == "bar", "Ranking viz type incorrect"
    assert not viz_ranking.get('sql_data').empty, "Ranking data empty"
    
    print("✅ DataMapper Conversion Tests Passed")

if __name__ == "__main__":
    test_nan_serialization()
    test_data_mapper_conversion()
