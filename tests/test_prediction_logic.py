
import sys
import os
import unittest
from unittest.mock import MagicMock, patch
import pandas as pd
import numpy as np

# Mock missing dependencies
from unittest.mock import MagicMock
import sys

# Helper to mock a module and its submodules
def mock_module(module_name):
    sys.modules[module_name] = MagicMock()

mock_module("langgraph")
mock_module("langgraph.graph")
mock_module("langgraph.checkpoint.memory")
mock_module("langgraph.prebuilt")
mock_module("langchain_core")
mock_module("langchain_core.messages")
mock_module("langchain_core.language_models")
mock_module("langchain_core.language_models.chat_models")
mock_module("langchain_core.prompts")
mock_module("langchain_core.output_parsers")
mock_module("langchain_core.runnables")
mock_module("langchain_core.tools")
mock_module("langchain_google_genai")
mock_module("dotenv")
mock_module("sqlalchemy")
mock_module("sklearn")
mock_module("sklearn.metrics")
mock_module("sklearn.preprocessing")
mock_module("torch")
mock_module("torch.nn")

# Add parent directory to path to import tools
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Now import the tool
from tools.prediction_tool import PredictionTool, PredictionSubgraphState, PredictionPromptMetadata, ModificationResult, PredictionResults

class TestPredictionTool(unittest.TestCase):
    def setUp(self):
        # Mock __init__ to avoid loading models and DB
        with patch("tools.prediction_tool.PredictionTool.__init__", return_value=None):
            self.tool = PredictionTool()
            
        # Mock necessary attributes
        self.tool.device = "cpu"
        self.tool.SCALER_HEAT = MagicMock()
        self.tool.SCALER_HEAT.inverse_transform.side_effect = lambda x: x # Identity
        self.tool.SCALER_IOD = MagicMock()
        self.tool.SCALER_IOD.inverse_transform.side_effect = lambda x: x # Identity
        
        self.tool.net = MagicMock()
        self.tool.net.return_value.cpu.return_value.detach.return_value.numpy.return_value.ravel.return_value = np.array([10.0])
        
        self.tool.iod_net = MagicMock()
        self.tool.iod_net.return_value.cpu.return_value.detach.return_value.numpy.return_value.ravel.return_value = np.array([5.0])
        
        # Mock helper methods
        self.tool._add_climate_params2 = MagicMock(side_effect=lambda df, date, task: df)
        self.tool._data_prep = MagicMock(return_value=(pd.DataFrame({"feat": [1]}), pd.DataFrame()))

    def test_extract_predicted_baseline_mixed(self):
        print("\nTesting _extract_predicted_baseline with mixed years...")
        
        # Setup state
        state = PredictionSubgraphState(query="test")
        state.parsed = PredictionPromptMetadata(
            target=["Qheat"],
            focus_years=[2030, 2031], # 2030 in DB, 2031 needs calc
            aggregation="unit",
            comparison=False,
            zone_or_global="global"
        )
        
        # Mock baseline_df with 2030_heat but not 2031_heat
        # Must include feature columns for calculation
        state.baseline_df = pd.DataFrame({
            "unit_id": ["u1"], "building_id": ["b1"], "area": [100],
            "2030_heat": [50.0],
            # Feature columns required for _run_mlp_prediction
            'formFactor': [1], 'widthToDepth': [1], 'unitwwrNorth': [0.5], 'unitwwrWest': [0.5], 
            'unitwwrSouth': [0.5], 'unitwwrEast': [0.5], 'skyExposureNorth': [1], 'skyExposureWest': [1], 
            'skyExposureSouth': [1], 'skyExposureEast': [1], 'HeatSet': [20], 'NumberOfPeople': [2], 
            'LightDens': [5], 'equipDens': [5], 'uWall': [0.5], 'uWindow': [2.0], 'uRoof': [0.3], 
            'uGroundFloor': [0.4], 'SHGCWindow': [0.6], 'Infiltration': [0.5], 'boilerEfficiency': [0.9], 
            'verticalBoundary': [1], 'heatingEndUse': [100], 'IOD': [10]
        })
        
        # Run
        result = self.tool._extract_predicted_baseline(state)
        heat_df = result["baseline_prediction"]["heating_df"]
        
        print("Result columns:", heat_df.columns)
        
        # Verify
        self.assertIn("2030_heat", heat_df.columns)
        self.assertIn("2031_heat", heat_df.columns)
        self.assertEqual(heat_df["2030_heat"].iloc[0], 50.0) # From DB
        # 2031 should be calculated (mocked to 10.0)
        self.assertEqual(heat_df["2031_heat"].iloc[0], 10.0) 

    def test_predict_modified_agent_specific_years(self):
        print("\nTesting _predict_modified_agent with specific years...")
        
        # Setup state
        state = PredictionSubgraphState(query="test")
        state.parsed = PredictionPromptMetadata(
            target=["Qheat"],
            focus_years=[2035], # Only 2035 requested
            aggregation="unit",
            comparison=False,
            zone_or_global="global"
        )
        
        # Mock modification result
        mod_df = pd.DataFrame({
            "unit_id": ["u1"], "building_id": ["b1"], "area": [100],
            # Feature columns
            'formFactor': [1], 'widthToDepth': [1], 'unitwwrNorth': [0.5], 'unitwwrWest': [0.5], 
            'unitwwrSouth': [0.5], 'unitwwrEast': [0.5], 'skyExposureNorth': [1], 'skyExposureWest': [1], 
            'skyExposureSouth': [1], 'skyExposureEast': [1], 'HeatSet': [20], 'NumberOfPeople': [2], 
            'LightDens': [5], 'equipDens': [5], 'uWall': [0.5], 'uWindow': [2.0], 'uRoof': [0.3], 
            'uGroundFloor': [0.4], 'SHGCWindow': [0.6], 'Infiltration': [0.5], 'boilerEfficiency': [0.9], 
            'verticalBoundary': [1], 'heatingEndUse': [100], 'IOD': [10]
        })
        
        state.modification_results = [
            ModificationResult(modified_df=mod_df, prediction=None)
        ]
        
        # Run
        result = self.tool._predict_modified_agent(state)
        res_mod = result["modification_results"][0]
        
        # Verify
        # Check that prediction only has 2035
        pred_heat = res_mod["prediction"]["heating_df"]
        print("Prediction columns:", pred_heat.columns)
        
        self.assertIn("2035_heat", pred_heat.columns)
        self.assertNotIn("2020_heat", pred_heat.columns)
        self.assertEqual(pred_heat["2035_heat"].iloc[0], 10.0) # Mocked value

if __name__ == "__main__":
    unittest.main()
