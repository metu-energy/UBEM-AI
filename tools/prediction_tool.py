# tools/sql_generator.py
import sys
import os
import html
# Add parent directory (flask-server) to path so we can import prompts
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
from prompts.prompt_manager import PromptManager

# Common libraries
import logging
import os
import re
from html import escape
# Typing utilities for data validation and schema definitions
from typing import TypedDict

# LangChain and LangGraph components for message handling and tool integration
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

# LangChain integrations for Gemini API in Google AI Studio and Vertex AI
#from langchain_google_vertexai import ChatVertexAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode


# Set logging level to ERROR to filter warnings
#logger = logging.getLogger()
#logger.setLevel(logging.ERROR)

from dotenv import load_dotenv 
from langchain_core.language_models.chat_models import BaseChatModel
#from langchain_core.exceptions import LangChainException

#load_dotenv()

from sklearn.metrics import r2_score
import numpy as np
import os
#import sklearn
#import matplotlib.pyplot as plt
import pandas as pd
import torch
#from sklearn.model_selection import train_test_split
#from sklearn.impute import SimpleImputer
import numpy as np
#from imblearn.over_sampling import SMOTENC
#from torch.utils.data import DataLoader
import sklearn.preprocessing as preprocessing
#from torch.utils.data import Dataset
#from torch.utils.data import random_split
from copy import deepcopy
from sqlalchemy import create_engine, text
from typing import Optional, List, Dict, Literal, TypedDict, Union, Any
from typing_extensions import TypedDict



class Model(torch.nn.Module):
    def __init__(self, s_in = 13, s_out = 1, layer_num=32, layer_size=16):
        super().__init__()

        self.in_layer = torch.nn.Linear(s_in, layer_size)

        self.hidden_layers = torch.nn.ModuleList([])

        for _ in range(layer_num-2):
            self.hidden_layers.append(torch.nn.Linear(layer_size, layer_size))

        self.out1 = torch.nn.Linear(layer_size, 1)

        self.relu = torch.nn.ReLU()
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, x):
        x = self.in_layer(x)
        x = self.relu(x)

        for layer in self.hidden_layers:
            x = layer(x)
            x = self.relu(x)

        y = self.out1(x)

        return y.squeeze()

pd.set_option('display.max_columns', None)

from pydantic import BaseModel, Field
import json

class PredictionResults(BaseModel):
    heating_df: pd.DataFrame
    iod_df: pd.DataFrame
    model_config = {
        "arbitrary_types_allowed": True
    }

class ModificationResult(BaseModel):
    modified_df: pd.DataFrame
    prediction: Optional[PredictionResults]
    model_config = {
        "arbitrary_types_allowed": True
    }

class PredictionPromptMetadata(BaseModel):
    target: List[Literal["Qheat", "IOD"]]  # Now a list, can be both
    focus_years: List[int]                 # Based on prompt (e.g., [2020]) or full range
    aggregation: Literal["unit", "building", "district"]  # Aggregation level
    comparison: bool
    zone_or_global: str                    # e.g. "0_4_2_5_res" or "global"
    modifications: Optional[List[Dict[str, Union[float, str]]]] = []
    #filters: Dict[str, str]                # e.g. {"uRoof": "< 0.3"}
    pre_filters: Dict[str, str] = {}   # Filters applied at SQL/unit level
    post_filters: Dict[str, str] = {}  # Filters applied after aggregation
    mean_over_time: Optional[bool] = False  # If prompt says "on average" or "over time"
    metric: Literal["total_kwh", "intensity_kwh_m2"] = "intensity_kwh_m2" # Default to intensity

class PredictionSubgraphState(BaseModel):
    query: str
    parsed: Optional[PredictionPromptMetadata] = None

    sql_code_baseline: Optional[str] = None
    baseline_df: Optional[pd.DataFrame] = None
    all_baseline_df: Optional[pd.DataFrame] = None
    baseline_prediction: Optional[PredictionResults] = None

    has_modification: Optional[bool] = False

    modified_df: Optional[pd.DataFrame] = None
    modified_prediction: Optional[PredictionResults] = None
    modification_results: Optional[List[ModificationResult]] = None

    filtered_baseline_df: Optional[pd.DataFrame] = None
    #filtered_modified_df: Optional[List[pd.DataFrame]] = None
    #filtered_modified_df: Optional[Union[pd.DataFrame, list[pd.DataFrame]]] = None
    #filtered_modified_df: Optional[List[Dict[str, Union[pd.DataFrame, Dict[str, pd.DataFrame]]]]] = None
    #filtered_modified_df: Optional[List[pd.DataFrame]] = Field(default_factory=list)
    filtered_modified_df: List[pd.DataFrame] = Field(default_factory=list)
    
    # Add support for filtered unit/building IDs from previous filtration
    filtered_unit_ids: Optional[List[str]] = None
    filtered_building_ids: Optional[List[str]] = None

    analysis_output: Optional[Dict] = None
    summary: Optional[str] = None
    
    # Store the generated pandas code for debugging
    pandas_code: Optional[str] = None

    model_config = {
        "arbitrary_types_allowed": True
    }


class PredictionTool:
    def __init__(self, llm: BaseChatModel, db_connection_string: str):
        load_dotenv()
        self.model = llm
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        # Load weather data once during initialization
        try:
            xls_0 = pd.ExcelFile("data/weather_metrics.xlsx")
            self.weather_data = pd.read_excel(xls_0, "Sayfa1")
            print("✅ Weather data loaded and cached successfully.")
        except Exception as e:
            print(f"⚠️ Warning: Could not load weather data: {e}")
            self.weather_data = None
            
        self._initialize_models()
        self._initialize_scalers()
        # CRITICAL FIX: Add pool_pre_ping=True to automatically reconnect if MySQL connection is stale/lost
        # Add pool_recycle to recycle connections before wait_timeout
        # Set isolation_level to prevent "Commands out of sync" errors
        socket_path = "/var/run/mysqld/mysqld.sock"
        self.engine = create_engine(
            db_connection_string, 
            pool_pre_ping=True, 
            pool_recycle=3600,
            isolation_level="READ COMMITTED",
            connect_args={"unix_socket": socket_path}
        )
        self.prediction_graph = self._build_graph()
        
        # Simple cache for predictions: key -> PredictionResults
        self._prediction_cache = {}

    def _initialize_models(self):
        """Loads the PyTorch models for heating and IOD predictions."""
        self.net = Model(27, 1, 4, 64).to(self.device)
        self.net.load_state_dict(torch.load("ml_models/TEST_LOSS_0.10323864966630936_R2_TEST_0.9892807006835938.pt", map_location=self.device))
        self.iod_net = Model(27, 1, 6, 64).to(self.device)
        self.iod_net.load_state_dict(torch.load("ml_models/TEST_LOSS_0.1282394677400589_R2_TEST_0.9836058616638184.pt", map_location=self.device))
        self.net.eval()
        self.iod_net.eval()

    def _add_climate_params(self, df, date):
        climate_cols = ["Annual Sum Heating Degree Days", "Annual Sum Cooling Degree Days","Median Dry Bulb Temperature","Annual Average Dry Bulb Temperature",	"Inter-quartile range of Dry Bulb Temperature",	"Median Dew Point Temperature","Annual Average Dew Point Temperature","Inter-quartile range of Dew Point Temperature","Annual Average of Global Horizontal Irradiation","Inter-quartile range of Global Horizontal Irradiation","Annual Average of Direct Normal Irradiation","Inter-quartile range of Direct Normal Irradiation","Annual Average of Relative Humidity"]

        if date == "2020":
            b = "data/updated_AllV4_2020.csv"
            b = pd.read_csv(b, decimal=",", usecols=climate_cols)
            b["Annual Sum Cooling Degree Days"] = 259.575
            b = b.iloc[1, :].values.flatten().tolist()
            for i in range(len(climate_cols)):
                df[climate_cols[i]] = b[i]
                df[climate_cols[i]] = df[climate_cols[i]].astype("float")
        elif date == "2050":
            c = "data/updated_AllV4_2050.csv"
            c = pd.read_csv(c, decimal=",", usecols=climate_cols)
            c["Annual Sum Cooling Degree Days"] = 596.925
            c = c.iloc[1, :].values.flatten().tolist()
            for i in range(len(climate_cols)):
                df[climate_cols[i]] = c[i]
                df[climate_cols[i]] = df[climate_cols[i]].astype("float")
        elif date == "2080":
            a = "data/updated_AllV4_2080.csv"
            a = pd.read_csv(a, decimal=",", usecols=climate_cols)
            a["Annual Sum Cooling Degree Days"] = 934.6
            a = a.iloc[1, :].values.flatten().tolist()
            for i in range(len(climate_cols)):
                df[climate_cols[i]] = a[i]
                df[climate_cols[i]] = df[climate_cols[i]].astype("float")
        else:
            raise ValueError("Invalid date provided for climate parameters.")
        return df

    def _add_climate_params2(self, df, date, task="heat"):
        # Use cached weather data if available
        if hasattr(self, 'weather_data') and self.weather_data is not None:
             b = self.weather_data
        else:
            # Fallback to reading file if cache is missing (legacy/error safety)
             xls_0 = pd.ExcelFile("data/weather_metrics.xlsx")
             b = pd.read_excel(xls_0, "Sayfa1")

        idx_mask = b.isin([date]).any(axis=1)
        if idx_mask.sum() == 0:
            raise ValueError(f"Year {date} not found in weather data")
        idx = b.Year.loc[idx_mask].index[0]

        if task == "heat":
            df["Annual Sum Heating Degree Days"] = b["HDD"][idx]
            df["Annual Average Dry Bulb Temperature"] = b["Temp"][idx]
            df["Annual Average of Global Horizontal Irradiation"] = b["GHR"][idx]
        else:
            df["Annual Sum Cooling Degree Days"] = b["CDD"][idx]
            df["Annual Average Dry Bulb Temperature"] = b["Temp"][idx]
            df["Annual Average of Global Horizontal Irradiation"] = b["GHR"][idx]
        return df

    def _initialize_scalers(self):
        """Generates and sets the scalers for all data."""
        self.SCALERS = {}
        features = ['formFactor', 'widthToDepth', 'unitwwrNorth', 'unitwwrWest', 'unitwwrSouth', 'unitwwrEast',
                    'skyExposureNorth', 'skyExposureWest', 'skyExposureSouth', 'skyExposureEast', 'HeatSet',
                    'NumberOfPeople', 'LightDens', 'equipDens', 'uWall', 'uWindow', 'uRoof', 'uGroundFloor', 'SHGCWindow',
                    'Infiltration', 'boilerEfficiency', 'verticalBoundary', 'heatingEndUse', 'IOD']

        a = pd.read_csv("data/2020_with_correct_uvalues.csv", delimiter=",", usecols=features)
        a = self._add_climate_params(a, "2020")

        b = pd.read_csv("data/2050_with_correct_uvalues.csv", delimiter=",", usecols=features)
        b = self._add_climate_params(b, "2050")

        c = pd.read_csv("data/2080_with_correct_uvalues.csv", delimiter=",", usecols=features)
        c = self._add_climate_params(c, "2080")

        combined = pd.concat([a, b, c])

        IOD_scaler = preprocessing.StandardScaler()
        Heat_scaler = preprocessing.StandardScaler()

        for ind in combined:
            if ind not in ["heatingEndUse", "IOD", "verticalBoundary"]:
                combined[ind] = combined[ind].astype(float)
                scaler = preprocessing.StandardScaler()
                scaler = scaler.fit(np.array(combined[ind]).reshape(-1, 1))
                combined[ind] = scaler.transform(np.array(combined[ind]).reshape(-1, 1))
                self.SCALERS[ind] = deepcopy(scaler)

        self.SCALER_IOD = deepcopy(IOD_scaler.fit(np.array(combined["IOD"]).reshape(-1, 1)))
        self.SCALER_HEAT = deepcopy(Heat_scaler.fit(np.array(combined["heatingEndUse"]).reshape(-1, 1)))

    def _data_prep(self, without_uval, task="heat", drop = True):

        for ind in without_uval:
            #print(ind, "COL")
            without_uval[ind] = without_uval[ind].astype(float)

        for ind in without_uval:
            if ind != "heatingEndUse" and ind != "IOD" and ind != "verticalBoundary":
                without_uval[ind] = self.SCALERS[ind].transform(np.array(without_uval[ind]).reshape(-1, 1))

        without_uval["IOD"] = self.SCALER_IOD.transform(np.array(without_uval["IOD"]).reshape(-1, 1))
        without_uval["heatingEndUse"] = self.SCALER_HEAT.transform(np.array(without_uval["heatingEndUse"]).reshape(-1, 1))

        expected_boundary_cols = [0.0, 1.0, 2.0]
        x = pd.get_dummies(without_uval["verticalBoundary"])
        for col in expected_boundary_cols:
            if col not in x.columns:
                x[col] = 0
        x = x[expected_boundary_cols]

        without_uval.drop("verticalBoundary", inplace=True, axis=1)
        without_uval = pd.concat([without_uval, x], axis=1)

        #display(without_uval)  # DO NOT FORGET TO COMMENT MAYBA :DD


        
        # CRITICAL FIX: Use column names instead of hardcoded indices
        # Extract target columns by name, not by position
        target_columns = ['heatingEndUse', 'IOD']
        feature_columns = [col for col in without_uval.columns if col not in target_columns]
        
        x = without_uval[feature_columns]

        if task == "heat":
            if 'heatingEndUse' not in without_uval.columns:
                raise ValueError(f"heatingEndUse column not found. Available columns: {list(without_uval.columns)}")
            y = without_uval[['heatingEndUse']]
        elif task == "iod":
            if 'IOD' not in without_uval.columns:
                raise ValueError(f"IOD column not found. Available columns: {list(without_uval.columns)}")
            y = without_uval[['IOD']]
        else:
            raise ValueError(f"Unknown task: {task}. Expected 'heat' or 'iod'.")

        #y /= np.mean(y)
        return (x,y)

    def _add_climate_params2(self, df, date, task="heat"):
        xls_0 = pd.ExcelFile("data/weather_metrics.xlsx")
        b = pd.read_excel(xls_0, "Sayfa1")
        idx_mask = b.isin([date]).any(axis=1)
        if idx_mask.sum() == 0:
            raise ValueError(f"Year {date} not found in weather data")
        idx = b.Year.loc[idx_mask].index[0]

        if task == "heat":
            df["Annual Sum Heating Degree Days"] = b["HDD"][idx]
            df["Annual Average Dry Bulb Temperature"] = b["Temp"][idx]
            df["Annual Average of Global Horizontal Irradiation"] = b["GHR"][idx]
        else:
            df["Annual Sum Cooling Degree Days"] = b["CDD"][idx]
            df["Annual Average Dry Bulb Temperature"] = b["Temp"][idx]
            df["Annual Average of Global Horizontal Irradiation"] = b["GHR"][idx]
        return df

    def _parse_prediction_prompt_agent(self, state: PredictionSubgraphState) -> dict:
        """
        Uses Gemini to parse the user query into structured prediction metadata.
        Adds the output to the 'parsed' and 'has_modification' fields of the state.
        """
        user_query = state.query
        prompt = PromptManager.PARSE_PREDICTION

        # Use fallback...
        messages = [
            {"role": "system", "content": PromptManager.PARSE_PREDICTION},
            {"role": "user", "content": user_query}
        ]

        response = self.model.invoke(messages)
        json_text = response.content.strip()

        # Safety cleanup
        if json_text.startswith("```json"):
            json_text = json_text[7:].strip()
        if json_text.endswith("```"):
            json_text = json_text[:-3].strip()

        try:
            parsed_json: dict[str, Any] = json.loads(json_text)
            print(f"🔍 PREDICTION DEBUG: Parsed Prediction JSON: {json.dumps(parsed_json, indent=2)}")

            # ✅ PATCH: Handle case where LLM returns a list of objects instead of a single dict
            if isinstance(parsed_json, list):
                if not parsed_json:
                    raise ValueError("LLM returned an empty list.")
                
                # Take the first item as the base
                merged_json = parsed_json[0]
                if not isinstance(merged_json, dict):
                     raise ValueError(f"Expected list of dicts, got list of {type(merged_json)}")

                # Collect modifications from all items
                all_mods = []
                for item in parsed_json:
                    if isinstance(item, dict):
                        mods = item.get("modifications", [])
                        if isinstance(mods, list):
                            all_mods.extend(mods)
                        elif isinstance(mods, dict):
                            all_mods.append(mods)
                
                # Update the base with collected modifications
                merged_json["modifications"] = all_mods
                parsed_json = merged_json

            # ✅ PATCH if any key is a list instead of dict
            for key in ["pre_filters", "post_filters"]:
                if isinstance(parsed_json.get(key), list):
                    parsed_json[key] = {}

            # ✅ Ensure modifications is always a list of dicts
            if isinstance(parsed_json.get("modifications"), dict):
                parsed_json["modifications"] = [parsed_json["modifications"]]

            parsed = PredictionPromptMetadata(**parsed_json)
            has_modification = bool(parsed.modifications)
            
            parsed = PredictionPromptMetadata(**parsed_json)
            has_modification = bool(parsed.modifications)

        except Exception as e:
            raise

        return {
            "parsed": parsed.model_dump(),
            "has_modification": has_modification
        }

    def _sql_baseline_agent(self, state: PredictionSubgraphState) -> dict:
        """
        Uses Gemini to generate an SQL query for the baseline DataFrame.
        Passes parsed prediction metadata (including pre_filters and modifications)
        to ensure only valid filtering is used.
        """
        if isinstance(state.parsed, dict):
            state.parsed = PredictionPromptMetadata(**state.parsed)

        parsed = state.parsed
        pre_filters = parsed.pre_filters or {}
        
        parsed = state.parsed
        pre_filters = parsed.pre_filters or {}

        parsed_json_str = json.dumps(parsed.model_dump(), indent=2)

        # Check if we have filtered IDs to constrain the query
        # CRITICAL FIX: Do NOT send the full list of IDs to the LLM.
        # It overflows the context window and causes truncated/malformed SQL.
        # Instead, we will inject the IN clause programmatically AFTER the LLM generates the base query.
        
        explicit_filter_msg = ""
        if state.filtered_unit_ids or state.filtered_building_ids:
             explicit_filter_msg = "\n\nNOTE: The user has selected specific units/buildings. I will apply the ID filtering automatically after you generate the base query. You do not need to add 'WHERE unit_id IN ...'."

        messages = [
            {"role": "system", "content": PromptManager.BASELINE_PREDICTION_SQL},
            {
                "role": "user",
                "content": f"""The user asked: {state.query}

    Here is the parsed query metadata (in JSON format):
    {parsed_json_str}

    IMPORTANT: Only select the year columns that match the target and focus_years from the metadata:
    - target: {parsed.target} (determines whether to select _heat, _iod, or both)
    - focus_years: {parsed.focus_years} (determines which specific years like 2026, 2030, etc.)

    This is a baseline prediction request. Only use `pre_filters` for the WHERE clause.
    Do NOT include anything from `modifications` in the WHERE clause.
    Do NOT select all year columns (2020-2080). Only select the specific ones requested.
    {explicit_filter_msg}
    """
            }
        ]

        response = self.model.invoke(messages)
        sql_code = response.content.strip()

        if sql_code.startswith("```sql"):
            sql_code = sql_code[6:].strip()
        if sql_code.endswith("```"):
            sql_code = sql_code[:-3].strip()

        # Programmatically inject the IN clause for filtered IDs
        # We use a subquery wrapper to avoid syntax errors with ORDER BY, LIMIT, or existing WHEREs
        
        # Remove trailing semicolon if present, as it breaks subqueries/appends
        sql_code = sql_code.rstrip(';')

        if state.filtered_unit_ids:
            # Sanitize IDs to be safe
            clean_ids = [str(uid).replace("'", "") for uid in state.filtered_unit_ids]
            ids_str = "', '".join(clean_ids)
            
            # Wrap in subquery to handle any previous clauses safely
            sql_code = f"SELECT * FROM ({sql_code}) AS baseline_sub WHERE unit_id IN ('{ids_str}')"
                
        elif state.filtered_building_ids:
            clean_ids = [str(bid).replace("'", "") for bid in state.filtered_building_ids]
            ids_str = "', '".join(clean_ids)
             
            # Wrap in subquery
            sql_code = f"SELECT * FROM ({sql_code}) AS baseline_sub WHERE building_id IN ('{ids_str}')"

        print(f"🔍 PREDICTION DEBUG: Generated SQL (with programmatic filtering): {sql_code}")

        return {
            "sql_code_baseline": sql_code
        }

    def _execute_sql_baseline(self, state: PredictionSubgraphState) -> dict:
        """
        Executes the SQL query stored in `sql_code_baseline` and returns the resulting baseline DataFrame.
        Assumes connection to a local MySQL database.
        """
        sql_query = state.sql_code_baseline
        df = pd.DataFrame() # Default empty

        try:
            # CRITICAL FIX: Use raw DBAPI connection with buffered=True
            # This is the ONLY reliable way to prevent "Commands out of sync" with mysql-connector-python
            raw_conn = self.engine.raw_connection()
            try:
                cursor = raw_conn.cursor()
                cursor.execute(sql_query)
                
                rows = cursor.fetchall()
                # Handle case where description might be None (e.g. valid but empty result)
                if cursor.description:
                    columns = [desc[0] for desc in cursor.description]
                    df = pd.DataFrame(rows, columns=columns)
                else:
                    df = pd.DataFrame(rows)

                # CRITICAL: Consume any remaining result sets to prevent "Commands out of sync"
                # This loop clears the connection state
                while cursor.nextset():
                    pass

                cursor.close()
                
                # Explicitly commit to satisfy some pool implementations and ensure clean state
                raw_conn.commit()

            except Exception as e:
                # Try to rollback on error to clean up transaction
                try:
                    raw_conn.rollback()
                except:
                    pass
                raise e
            finally:
                # Always put the connection back in the pool
                raw_conn.close()
        except Exception as e:
            # Re-raise to let the graph handle it, but log if needed
            print(f"SQL Execution Error: {e}")
            raise
        
        return {"baseline_df": df}

    def _run_mlp_prediction(self, df: pd.DataFrame, years: List[int]) -> PredictionResults:
        """
        Runs the MLP model for the specified years using the provided DataFrame (which must contain feature columns).
        Returns a PredictionResults object with the predicted heating and IOD values.
        """

        if df.empty:
            return PredictionResults(
                heating_df=pd.DataFrame(columns=["unit_id", "building_id", "area"]),
                iod_df=pd.DataFrame(columns=["unit_id", "building_id", "area"])
            )

        # CRITICAL FIX: Check if we have required model input columns
        required_model_cols = ['formFactor', 'widthToDepth', 'unitwwrNorth', 'unitwwrWest', 'unitwwrSouth', 'unitwwrEast',
                'skyExposureNorth', 'skyExposureWest', 'skyExposureSouth', 'skyExposureEast', 'HeatSet',
                'NumberOfPeople', 'LightDens', 'equipDens', 'uWall', 'uWindow', 'uRoof', 'uGroundFloor', 'SHGCWindow',
                'Infiltration', 'boilerEfficiency', 'verticalBoundary', 'heatingEndUse', 'IOD']
        
        # Check if we have the columns, if not try to get them from baseline if possible or error out
        missing_cols = [col for col in required_model_cols if col not in df.columns]
        if missing_cols:
            return PredictionResults(
                heating_df=pd.DataFrame(columns=["unit_id", "building_id", "area"]),
                iod_df=pd.DataFrame(columns=["unit_id", "building_id", "area"])
            )

        id_cols = df[["unit_id", "building_id", "area"]].reset_index(drop=True)
        
        # CRITICAL FIX: Only keep the required model columns, filter out historical data columns
        # Historical columns like 2020_heat, 2025_heat, etc. should not be used as model features
        keep_cols = ["unit_id", "building_id", "area"] + required_model_cols
        available_keep_cols = [col for col in keep_cols if col in df.columns]
        df_filtered = df[available_keep_cols].copy()
        df_model = df_filtered.drop(columns=["unit_id", "building_id", "area"], errors="ignore")

        heat_preds_all_years = {}
        iod_preds_all_years = {}

        for year in years:
            try:
                df_heat = self._add_climate_params2(df_model.copy(), year, task="heat")
                df_iod = self._add_climate_params2(df_model.copy(), year, task="iod")

                x_heat, _ = self._data_prep(df_heat, task="heat", drop=True)
                x_iod, _ = self._data_prep(df_iod, task="iod", drop=True)

                if x_heat.empty or x_iod.empty:
                    heat_preds_all_years[str(year)] = np.zeros(len(id_cols))
                    iod_preds_all_years[str(year)] = np.zeros(len(id_cols))
                    continue

                x_heat_tensor = torch.tensor(x_heat.to_numpy(dtype=np.float32)).to(self.device)
                x_iod_tensor = torch.tensor(x_iod.to_numpy(dtype=np.float32)).to(self.device)

                y_heat = self.net(x_heat_tensor).cpu().detach().numpy().ravel()
                y_iod = self.iod_net(x_iod_tensor).cpu().detach().numpy().ravel()

                y_heat = self.SCALER_HEAT.inverse_transform(y_heat.reshape(-1, 1)).ravel()
                y_iod = self.SCALER_IOD.inverse_transform(y_iod.reshape(-1, 1)).ravel()

                y_heat[y_heat < 0] = 0
                y_iod[y_iod < 0] = 0

                heat_preds_all_years[str(year)] = y_heat
                iod_preds_all_years[str(year)] = y_iod

            except Exception as e:
                # Fill with zeros or NaNs to avoid crashing
                heat_preds_all_years[str(year)] = np.zeros(len(id_cols))
                iod_preds_all_years[str(year)] = np.zeros(len(id_cols))

        heating_df = pd.concat([id_cols, pd.DataFrame(heat_preds_all_years)], axis=1)
        iod_df = pd.concat([id_cols, pd.DataFrame(iod_preds_all_years)], axis=1)

        heating_df = heating_df.rename(columns={str(y): f"{y}_heat" for y in years})
        iod_df = iod_df.rename(columns={str(y): f"{y}_iod" for y in years})

        return PredictionResults(
            heating_df=heating_df,
            iod_df=iod_df
        )

    def _extract_predicted_baseline(self, state: PredictionSubgraphState) -> dict:
        """
        Extracts precomputed prediction columns (e.g. 2040_heat or 2025_iod)
        from the baseline_df according to the target and focus years.
        Falls back to generating predictions if precomputed columns don't exist.
        """

        df = state.baseline_df
        parsed = state.parsed
        target = parsed.target  # "Qheat" or "IOD" or list
        if isinstance(target, str):
            target = [target]
            
        years = parsed.focus_years  # List[int], e.g. [2020, 2040]

        # Check which columns actually exist in the dataframe
        available_columns = list(df.columns)

        # 1. Identify which years are available in DB and which need calculation
        years_in_db = []
        years_to_calc = []
        
        # We check if *any* requested target column exists for a year to consider it "in db"
        # But strictly speaking, we should check per target. 
        # For simplicity, if 2020_heat exists, we assume 2020 is a "DB year".
        # If the user asks for IOD and it's missing, we might have an issue if we assume it's there.
        # Let's be more robust: check if ALL requested target columns for a year exist.
        
        for year in years:
            missing_for_year = False
            if "Qheat" in target and f"{year}_heat" not in df.columns:
                missing_for_year = True
            if "IOD" in target and f"{year}_iod" not in df.columns:
                missing_for_year = True
            
            if missing_for_year:
                years_to_calc.append(year)
            else:
                years_in_db.append(year)

        # 2. Extract available years
        def extract_available_columns(df, years, suffix):
            """Extract only columns that actually exist in the dataframe"""
            base_cols = ["unit_id", "building_id", "area"]
            available_base_cols = [col for col in base_cols if col in df.columns]
            
            requested_cols = [f"{year}_{suffix}" for year in years]
            available_cols = [col for col in requested_cols if col in df.columns]
            
            if not available_cols:
                return pd.DataFrame()
            
            # Ensure we have the base cols + requested cols
            # We might need to merge if we do this separately for heat/iod
            return df[available_base_cols + available_cols].copy()

        # Initialize empty result DFs
        base_cols = ["unit_id", "building_id", "area"]
        available_base_cols = [col for col in base_cols if col in df.columns]
        
        # Start with just IDs
        final_heat_df = df[available_base_cols].copy()
        final_iod_df = df[available_base_cols].copy()
        
        # --- Handle DB Years ---
        if years_in_db:
            if "Qheat" in target:
                db_heat = extract_available_columns(df, years_in_db, "heat")
                if not db_heat.empty:
                    final_heat_df = final_heat_df.merge(db_heat, on=available_base_cols, how="left")
            
            if "IOD" in target:
                db_iod = extract_available_columns(df, years_in_db, "iod")
                if not db_iod.empty:
                    final_iod_df = final_iod_df.merge(db_iod, on=available_base_cols, how="left")

        # --- Handle Calculated Years ---
        if years_to_calc:
            # We need feature columns to run predictions
            # Assuming baseline_df has them. If not, we can't predict.
            # The SQL query usually selects * or specific columns. 
            # We need to ensure features are present.
            
            # Run prediction
            calc_results = self._run_mlp_prediction(df, years_to_calc)
            
            if "Qheat" in target and not calc_results.heating_df.empty:
                # Merge calculated heat
                # calc_results.heating_df has [unit_id, building_id, area, 2034_heat, ...]
                final_heat_df = final_heat_df.merge(calc_results.heating_df, on=available_base_cols, how="left")
                
            if "IOD" in target and not calc_results.iod_df.empty:
                final_iod_df = final_iod_df.merge(calc_results.iod_df, on=available_base_cols, how="left")
        
        return {
            "baseline_prediction": {
                "heating_df": final_heat_df,
                "iod_df": final_iod_df
            }
        }

    def _modify_baseline_agent(self, state: PredictionSubgraphState) -> dict:
        baseline_df = state.baseline_df.copy()
        if baseline_df.empty:
            return {"modification_results": []}
        
        modification_query = state.query
        parsed_mods = state.parsed.modifications if state.parsed and state.parsed.modifications else []
        
        feature_cols = ['heatingEndUse', 'IOD',
            'formFactor', 'widthToDepth', 'unitwwrNorth', 'unitwwrWest', 'unitwwrSouth', 'unitwwrEast',
            'skyExposureNorth', 'skyExposureWest', 'skyExposureSouth', 'skyExposureEast', 'HeatSet',
            'NumberOfPeople', 'LightDens', 'equipDens', 'uWall', 'uWindow', 'uRoof', 'uGroundFloor',
            'SHGCWindow', 'Infiltration', 'boilerEfficiency', 'verticalBoundary'
        ]
        
        df_trimmed = baseline_df[["unit_id", "building_id", "area"] + feature_cols].copy()
        valid_columns = list(df_trimmed.columns)
        
        # Valid columns cleaning
        valid_columns_clean = []
        for col in valid_columns:
            if col:
                clean_col = str(col).strip().strip('"').strip("'").strip()
                if clean_col:
                    valid_columns_clean.append(clean_col)

        # Create the message template
        try:
            system_content = PromptManager.MODIFICATION_AGENT.format(valid_columns=", ".join(valid_columns_clean))
        except KeyError as e:
            system_content = PromptManager.MODIFICATION_AGENT.replace("{valid_columns}", ", ".join(valid_columns_clean))

        modification_results: List[ModificationResult] = []
        all_pandas_code = []

        # Iterate through EACH modification scenario
        for i, mod in enumerate(parsed_mods):
            # 1. Baseline / Empty Modification
            if not mod:
                modification_results.append(ModificationResult(
                    modified_df=df_trimmed.copy(),
                    prediction=PredictionResults(
                        heating_df=pd.DataFrame(),
                        iod_df=pd.DataFrame()
                    )
                ))
                all_pandas_code.append(f"# Scenario {i+1} (Baseline): No modifications")
                continue

            # 2. Construction Prompt for SPECIFIC modification
            messages = [
                {"role": "system", "content": system_content},
                {"role": "user", "content": f"""The parsed modifications are: {mod}
(This is scenario {i+1} of {len(parsed_mods)}).
User query for context: {modification_query}
IMPORTANT: Generate pandas code to apply ONLY these specific modifications."""}
            ]

            try:
                response = self.model.invoke(messages)
                code_output = response.content.strip()

                if code_output.startswith("```python"):
                    code_output = code_output[9:].strip()
                if code_output.endswith("```"):
                    code_output = code_output[:-3].strip()
                
                all_pandas_code.append(f"# Scenario {i+1}:\n{code_output}")

                # Execute code
                df_copy = df_trimmed.copy()
                local_env = {"df": df_copy}
                
                if "No modifications needed" in code_output:
                     modification_results.append(ModificationResult(
                        modified_df=df_trimmed.copy(),
                        prediction=PredictionResults(heating_df=pd.DataFrame(), iod_df=pd.DataFrame())
                    ))
                     continue

                for line in code_output.splitlines():
                    if line.strip() and not line.strip().startswith('#') and "---" not in line:
                         exec(line.strip(), {}, local_env)
                
                modified_df = local_env["df"]
                if modified_df.empty:
                    modified_df = df_trimmed.head(1).copy()

                modification_results.append(ModificationResult(
                    modified_df=modified_df,
                    prediction=PredictionResults(heating_df=pd.DataFrame(), iod_df=pd.DataFrame())
                ))

            except Exception as e:
                print(f"Error processing scenario {i+1}: {e}")
                modification_results.append(ModificationResult(
                    modified_df=df_trimmed.copy(),
                    prediction=PredictionResults(heating_df=pd.DataFrame(), iod_df=pd.DataFrame())
                ))
                all_pandas_code.append(f"# Scenario {i+1}: Error - {e}")

        return {
            "modification_results": modification_results,
            "pandas_code": "\n\n".join(all_pandas_code)
        }

    def _predict_modified_agent(self, state: PredictionSubgraphState) -> dict:
        """
        Runs MLP prediction for modified dataframes, only for the requested years.
        """
        # Use requested years instead of hardcoded range
        years = state.parsed.focus_years if state.parsed and state.parsed.focus_years else list(range(2020, 2085, 5))

        mod_results = [
            mod if isinstance(mod, ModificationResult) else ModificationResult(**mod)
            for mod in state.modification_results or []
        ]
        new_results: List[ModificationResult] = []

        for i, mod in enumerate(mod_results):
            df = mod.modified_df.copy()
            if df.empty:
                print(f"WARNING: Modified DataFrame {i} is empty after modifications. Skipping predictions.")
                # Return empty prediction results
                empty_prediction = PredictionResults(
                    heating_df=pd.DataFrame(columns=["unit_id", "building_id", "area"]),
                    iod_df=pd.DataFrame(columns=["unit_id", "building_id", "area"])
                )
                new_results.append(ModificationResult(
                    modified_df=mod.modified_df,
                    prediction=empty_prediction
                ))
                continue
                
            # Run prediction using helper
            prediction = self._run_mlp_prediction(df, years)

            updated_mod = ModificationResult(
                modified_df=mod.modified_df,
                prediction=prediction
            )

            new_results.append(updated_mod)

        print("Modified prediction complete.")
        return {"modification_results": [mod.model_dump() for mod in new_results]}
    
    def _apply_post_filters(self, df: pd.DataFrame, filters: dict) -> pd.DataFrame:
        df_filtered = df.copy()

        for col, condition in filters.items():
            try:
                if col not in df_filtered.columns:
                    print(f"Column `{col}` not found in DataFrame. Skipping...")
                    continue
                print(f"Applying filter: `{col}` {condition} on {len(df_filtered)} rows...")
                if match := re.match(r"top (\d+)%", condition.lower()):
                    pct = float(match.group(1)) / 100
                    threshold = df_filtered[col].quantile(1 - pct)
                    df_filtered = df_filtered[df_filtered[col] >= threshold]
                elif match := re.match(r"bottom (\d+)%", condition.lower()):
                    pct = float(match.group(1)) / 100
                    threshold = df_filtered[col].quantile(pct)
                    df_filtered = df_filtered[df_filtered[col] <= threshold]
                elif re.match(r"(>=|<=|>|<|==|!=)\s*-?\d+(\.\d+)?", condition.strip()):
                    df_filtered = df_filtered.query(f"`{col}` {condition.strip()}")
                else:
                    print(f"Unknown filter format for column `{col}`: {condition}. Skipping...")
                print(f"Filtered down to {len(df_filtered)} rows.")
            except Exception as e:
                print(f"Failed to apply post-filter: {col} {condition}\n  {e}")

        return df_filtered

    def _building_level_aggregator(self, state: PredictionSubgraphState) -> dict:
        """Enhanced aggregator that filters to target years only while preserving building characteristics for correlation analysis"""
        aggregation = state.parsed.aggregation
        post_filters = state.parsed.post_filters or {}
        target_years = state.parsed.focus_years  # Get target years from parsed metadata
        
        target_years = state.parsed.focus_years  # Get target years from parsed metadata
        
        baseline_results = state.baseline_prediction
        if isinstance(baseline_results, dict):
            baseline_results = PredictionResults(**baseline_results)

        modified_results_list: List[ModificationResult] = [
            mod if isinstance(mod, dict) else mod
            for mod in state.modification_results or []
        ]

        def filter_to_target_years_and_metrics(df: pd.DataFrame, target_years: List[int], requested_targets: List[str]) -> pd.DataFrame:
            """Filter DataFrame to only include target years and metrics requested by user"""
            if df.empty:
                return df
                
            # Identify columns that match both target years and requested metrics
            target_cols = []
            for target in requested_targets:
                suffix = "heat" if target == "Qheat" else "iod"  # Qheat -> heat columns
                for year in target_years:
                    col_name = f"{year}_{suffix}"
                    if col_name in df.columns:
                        target_cols.append(col_name)
            
            # Keep ID columns plus target columns
            id_cols = [col for col in df.columns if col in ["unit_id", "building_id", "area"]]
            filtered_cols = id_cols + target_cols
            
            id_cols = [col for col in df.columns if col in ["unit_id", "building_id", "area"]]
            filtered_cols = id_cols + target_cols
            return df[filtered_cols] if filtered_cols else df


        def aggregate_building(df: pd.DataFrame, target: str) -> pd.DataFrame:
            if df.empty or "building_id" not in df.columns:
                return pd.DataFrame()

            metric = state.parsed.metric if state.parsed and hasattr(state.parsed, 'metric') else "intensity_kwh_m2"
            metric = state.parsed.metric if state.parsed and hasattr(state.parsed, 'metric') else "intensity_kwh_m2"

            if target == "Qheat":
                heat_cols = [col for col in df.columns if "_heat" in col]
                if not heat_cols:
                    return pd.DataFrame()
                df["area"] = df["area"].astype(float)
                
                if metric == "total_kwh":
                    # Calculate Total kWh: Sum(intensity * area)
                    return (
                        df.groupby("building_id", group_keys=False)
                        .apply(lambda g: pd.Series({
                            col: (g[col] * g["area"]).sum() 
                            for col in heat_cols
                        }))
                        .reset_index()
                    )
                else:
                    # Calculate Intensity (kWh/m2): Sum(intensity * area) / Sum(area)
                    return (
                        df.groupby("building_id", group_keys=False)
                        .apply(lambda g: pd.Series({
                            col: (g[col] * g["area"]).sum() / g["area"].sum() if g["area"].sum() > 0 else 0
                            for col in heat_cols
                        }))
                        .reset_index()
                    )

            elif target == "IOD":
                iod_cols = [col for col in df.columns if "_iod" in col]
                if not iod_cols:
                    return pd.DataFrame()
                return df.groupby("building_id")[iod_cols].mean().reset_index()
            else:
                return pd.DataFrame()

        def apply_if_filters(df: pd.DataFrame) -> pd.DataFrame:
            if post_filters and not df.empty:
                print(f"🔍 PREDICTION DEBUG: Applying post-filters: {post_filters}")
                print(f"🔍 PREDICTION DEBUG: Rows before filter: {len(df)}")
                filtered_df = self._apply_post_filters(df, post_filters)
                print(f"🔍 PREDICTION DEBUG: Rows after filter: {len(filtered_df)}")
                return filtered_df
            else:
                print(f"🔍 PREDICTION DEBUG: No post-filters to apply or empty dataframe.")
                return df

        # Get target list from parsed metadata - respect user's specific request
        targets = state.parsed.target if isinstance(state.parsed.target, list) else [state.parsed.target]
        include_qheat = "Qheat" in targets
        include_iod = "IOD" in targets

        # === UNIT LEVEL ===
        if aggregation == "unit":
            # Process baseline data
            df_heat_full = baseline_results.heating_df if include_qheat else pd.DataFrame()
            df_iod_full = baseline_results.iod_df if include_iod else pd.DataFrame()

            # Filter to target years and metrics BEFORE merging
            df_heat_filtered = filter_to_target_years_and_metrics(df_heat_full, target_years, ["Qheat"]) if include_qheat else pd.DataFrame()
            df_iod_filtered = filter_to_target_years_and_metrics(df_iod_full, target_years, ["IOD"]) if include_iod else pd.DataFrame()

            # Merge filtered data
            df_merged = pd.DataFrame()
            if include_qheat and include_iod and not df_heat_filtered.empty and not df_iod_filtered.empty:
                df_merged = df_heat_filtered.merge(df_iod_filtered, on=["unit_id", "building_id", "area"], how="outer")
            elif include_qheat and not df_heat_filtered.empty:
                df_merged = df_heat_filtered
            elif include_iod and not df_iod_filtered.empty:
                df_merged = df_iod_filtered

            # Apply post-filters
            df_merged = apply_if_filters(df_merged)
            
            # NEW: Merge baseline input features for analysis (same as modified scenarios)
            if not df_merged.empty and not state.baseline_df.empty:
                # Define features to keep
                feature_cols = ['formFactor', 'widthToDepth', 'unitwwrNorth', 'unitwwrWest', 'unitwwrSouth', 'unitwwrEast',
                                'skyExposureNorth', 'skyExposureWest', 'skyExposureSouth', 'skyExposureEast', 'HeatSet',
                                'NumberOfPeople', 'LightDens', 'equipDens', 'uWall', 'uWindow', 'uRoof', 'uGroundFloor',
                                'SHGCWindow', 'Infiltration', 'boilerEfficiency', 'verticalBoundary']
                
                # Only keep available features
                available_feats = [c for c in feature_cols if c in state.baseline_df.columns]
                if available_feats:
                    # Select features + join keys
                    cols_to_select = ['unit_id'] + [c for c in available_feats if c != 'unit_id']
                    feats_df = state.baseline_df[cols_to_select].copy()
                    
                    # Merge with df_merged
                    df_merged = df_merged.merge(feats_df, on='unit_id', how='left', suffixes=('', '_baseline'))
            
            # Store FILTERED baseline (target years only) with features
            state.filtered_baseline_df = df_merged


            # Process modifications
            filtered_modifications = []
            for mod in modified_results_list:
                preds = mod.prediction if hasattr(mod, 'prediction') else mod.get('prediction', PredictionResults(heating_df=pd.DataFrame(), iod_df=pd.DataFrame()))
                
                df_heat_mod_full = preds.heating_df if include_qheat else pd.DataFrame()
                df_iod_mod_full = preds.iod_df if include_iod else pd.DataFrame()

                # Filter modifications to target years and metrics - use targets list instead of individual flags
                df_heat_mod_filtered = filter_to_target_years_and_metrics(df_heat_mod_full, target_years, ["Qheat"]) if include_qheat else pd.DataFrame()
                df_iod_mod_filtered = filter_to_target_years_and_metrics(df_iod_mod_full, target_years, ["IOD"]) if include_iod else pd.DataFrame()

                # Merge filtered modification data
                df_mod = pd.DataFrame()
                if include_qheat and include_iod and not df_heat_mod_filtered.empty and not df_iod_mod_filtered.empty:
                    df_mod = df_heat_mod_filtered.merge(df_iod_mod_filtered, on=["unit_id", "building_id", "area"], how="outer")
                elif include_qheat and not df_heat_mod_filtered.empty:
                    df_mod = df_heat_mod_filtered
                elif include_iod and not df_iod_mod_filtered.empty:
                    df_mod = df_iod_mod_filtered

                # Merge input features from modified_df for analysis
                mod_df_input = mod.modified_df if hasattr(mod, 'modified_df') else mod.get('modified_df')
                if isinstance(mod_df_input, pd.DataFrame) and not mod_df_input.empty and not df_mod.empty:
                    # Define features to keep
                    feature_cols = ['formFactor', 'widthToDepth', 'unitwwrNorth', 'unitwwrWest', 'unitwwrSouth', 'unitwwrEast',
                                    'skyExposureNorth', 'skyExposureWest', 'skyExposureSouth', 'skyExposureEast', 'HeatSet',
                                    'NumberOfPeople', 'LightDens', 'equipDens', 'uWall', 'uWindow', 'uRoof', 'uGroundFloor',
                                    'SHGCWindow', 'Infiltration', 'boilerEfficiency', 'verticalBoundary']
                    
                    # Only keep available features
                    available_feats = [c for c in feature_cols if c in mod_df_input.columns]
                    if available_feats:
                        # Select features + join keys
                        cols_to_select = ['unit_id'] + [c for c in available_feats if c != 'unit_id']
                        feats_df = mod_df_input[cols_to_select].copy()
                        
                        # Merge with df_mod
                        df_mod = df_mod.merge(feats_df, on='unit_id', how='left', suffixes=('', '_input'))

                df_mod = apply_if_filters(df_mod)
                filtered_modifications.append(df_mod)


            state.filtered_modified_df = filtered_modifications
            
            return {
                "filtered_baseline_df": state.filtered_baseline_df,
                "filtered_modified_df": state.filtered_modified_df
            }

        # === BUILDING LEVEL ===
        # Process full data first, then filter
        agg_heat_full = aggregate_building(baseline_results.heating_df, "Qheat") if include_qheat else pd.DataFrame()
        agg_iod_full = aggregate_building(baseline_results.iod_df, "IOD") if include_iod else pd.DataFrame()

        # Filter aggregated data to target years and metrics
        agg_heat_filtered = filter_to_target_years_and_metrics(agg_heat_full, target_years, ["Qheat"]) if include_qheat else pd.DataFrame()
        agg_iod_filtered = filter_to_target_years_and_metrics(agg_iod_full, target_years, ["IOD"]) if include_iod else pd.DataFrame()

        # Merge filtered aggregated data
        df_merged = pd.DataFrame()
        if include_qheat and include_iod and not agg_heat_filtered.empty and not agg_iod_filtered.empty:
            df_merged = agg_heat_filtered.merge(agg_iod_filtered, on="building_id", how="outer")
        elif include_qheat and not agg_heat_filtered.empty:
            df_merged = agg_heat_filtered
        elif include_iod and not agg_iod_filtered.empty:
            df_merged = agg_iod_filtered

        # NEW: Aggregate baseline building characteristics to building level
        if not df_merged.empty and "building_id" in state.baseline_df.columns:
            feature_cols = ['formFactor', 'widthToDepth', 'unitwwrNorth', 'unitwwrWest', 'unitwwrSouth', 'unitwwrEast',
                            'skyExposureNorth', 'skyExposureWest', 'skyExposureSouth', 'skyExposureEast', 'HeatSet',
                            'NumberOfPeople', 'LightDens', 'equipDens', 'uWall', 'uWindow', 'uRoof', 'uGroundFloor',
                            'SHGCWindow', 'Infiltration', 'boilerEfficiency', 'verticalBoundary']
            
            available_feats = [c for c in feature_cols if c in state.baseline_df.columns]
            
            if available_feats:
                # Aggregate features: U-values use max (worst case), others use mean
                agg_dict = {}
                for feat in available_feats:
                    if feat in ['uWall', 'uWindow', 'uRoof', 'uGroundFloor']:
                        agg_dict[feat] = 'max'  # Worst case U-value for building
                    else:
                        agg_dict[feat] = 'mean'  # Average for other features
                
                baseline_feats_df = state.baseline_df.groupby('building_id')[available_feats].agg(agg_dict).reset_index()
                df_merged = df_merged.merge(baseline_feats_df, on='building_id', how='left', suffixes=('', '_baseline'))

        df_merged = apply_if_filters(df_merged)
        state.filtered_baseline_df = df_merged

        # Process building-level modifications
        aggregated_modifications = []
        for mod in modified_results_list:
            preds = mod.prediction if hasattr(mod, 'prediction') else mod.get('prediction', PredictionResults(heating_df=pd.DataFrame(), iod_df=pd.DataFrame()))
            
            heat_agg_full = aggregate_building(preds.heating_df, "Qheat") if include_qheat else pd.DataFrame()
            iod_agg_full = aggregate_building(preds.iod_df, "IOD") if include_iod else pd.DataFrame()

            # Filter to target years and metrics
            heat_agg_filtered = filter_to_target_years_and_metrics(heat_agg_full, target_years, ["Qheat"]) if include_qheat else pd.DataFrame()
            iod_agg_filtered = filter_to_target_years_and_metrics(iod_agg_full, target_years, ["IOD"]) if include_iod else pd.DataFrame()

            # Merge filtered data
            df_mod = pd.DataFrame()
            if include_qheat and include_iod and not heat_agg_filtered.empty and not iod_agg_filtered.empty:
                df_mod = heat_agg_filtered.merge(iod_agg_filtered, on="building_id", how="outer")
            elif include_qheat and not heat_agg_filtered.empty:
                df_mod = heat_agg_filtered
            elif include_iod and not iod_agg_filtered.empty:
                df_mod = iod_agg_filtered

            # NEW: Aggregate modified building characteristics to building level
            mod_df_input = mod.modified_df if hasattr(mod, 'modified_df') else mod.get('modified_df')
            if isinstance(mod_df_input, pd.DataFrame) and not mod_df_input.empty and not df_mod.empty and 'building_id' in mod_df_input.columns:
                feature_cols = ['formFactor', 'widthToDepth', 'unitwwrNorth', 'unitwwrWest', 'unitwwrSouth', 'unitwwrEast',
                                'skyExposureNorth', 'skyExposureWest', 'skyExposureSouth', 'skyExposureEast', 'HeatSet',
                                'NumberOfPeople', 'LightDens', 'equipDens', 'uWall', 'uWindow', 'uRoof', 'uGroundFloor',
                                'SHGCWindow', 'Infiltration', 'boilerEfficiency', 'verticalBoundary']
                
                available_feats = [c for c in feature_cols if c in mod_df_input.columns]
                
                if available_feats:
                    # Aggregate features: U-values use max (worst case), others use mean
                    agg_dict = {}
                    for feat in available_feats:
                        if feat in ['uWall', 'uWindow', 'uRoof', 'uGroundFloor']:
                            agg_dict[feat] = 'max'
                        else:
                            agg_dict[feat] = 'mean'
                    
                    mod_feats_df = mod_df_input.groupby('building_id')[available_feats].agg(agg_dict).reset_index()
                    df_mod = df_mod.merge(mod_feats_df, on='building_id', how='left', suffixes=('', '_input'))

            df_mod = apply_if_filters(df_mod)
            
            aggregated_modifications.append(df_mod)

        state.filtered_modified_df = aggregated_modifications

        return {
            "filtered_baseline_df": state.filtered_baseline_df,
            "filtered_modified_df": state.filtered_modified_df
        }


    def _post_prediction_analyzer(self, state: PredictionSubgraphState) -> dict:
        """
        Compares baseline and modified prediction results (after building-level aggregation if needed).
        Computes mean, std, and percent change for target years.
        """

        parsed = state.parsed
        target = parsed.target  # "Qheat", "IOD", or "both"
        years = parsed.focus_years

        # 🔧 Safe handling to avoid ambiguous truth value errors
        baseline_df = state.filtered_baseline_df if isinstance(state.filtered_baseline_df, pd.DataFrame) else pd.DataFrame()
        modified_dfs = state.filtered_modified_df if isinstance(state.filtered_modified_df, list) else []

        baseline_summary = {}
        modification_summaries = []

        def compute_stats(df: pd.DataFrame, suffix: str):
            return {
                year: {
                    "mean": df[f"{year}_{suffix}"].mean() if f"{year}_{suffix}" in df else None,
                    "std": df[f"{year}_{suffix}"].std() if f"{year}_{suffix}" in df else None
                }
                for year in years
            }

        def compute_percent_change(mod_df: pd.DataFrame, base_stats: dict, suffix: str):
            return {
                year: {
                    "mean": mod_df[f"{year}_{suffix}"].mean() if f"{year}_{suffix}" in mod_df else None,
                    "std": mod_df[f"{year}_{suffix}"].std() if f"{year}_{suffix}" in mod_df else None,
                    "percent_change": (
                        100 * (mod_df[f"{year}_{suffix}"].mean() - base_stats[year]["mean"]) / (base_stats[year]["mean"] + 1e-6)
                        if base_stats[year]["mean"] is not None else None
                    )
                }
                for year in years
            }

        if target in ("Qheat", "IOD"):
            suffix = "heat" if target == "Qheat" else "iod"
            base_stats = compute_stats(baseline_df, suffix)
            baseline_summary[target] = base_stats

            for mod_df in modified_dfs:
                mod_stats = compute_percent_change(mod_df, base_stats, suffix)
                modification_summaries.append(mod_stats)

        else:  # Both Qheat and IOD
            base_heat_stats = compute_stats(baseline_df, "heat")
            base_iod_stats = compute_stats(baseline_df, "iod")
            baseline_summary = {"Qheat": base_heat_stats, "IOD": base_iod_stats}

            for mod_df in modified_dfs:
                heat_stats = compute_percent_change(mod_df, base_heat_stats, "heat")
                iod_stats = compute_percent_change(mod_df, base_iod_stats, "iod")
                modification_summaries.append({
                    "Qheat": heat_stats,
                    "IOD": iod_stats
                })

        return {
            "analysis_output": {
                "baseline_summary": baseline_summary,
                "modification_summaries": modification_summaries
            }
        }

    def _summarization_agent(self, state: PredictionSubgraphState) -> dict:
        """
        Uses an LLM to summarize the result of the analysis and answer the user’s question.
        """
        system_prompt = PromptManager.SUMMARY_AGENT

        metadata_str = state.parsed.model_dump_json(indent=2) if isinstance(state.parsed, BaseModel) else str(state.parsed)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"""
    User Query:
    {state.query}

    Parsed Metadata:
    {metadata_str}

    Analysis Output:
    {state.analysis_output}
    """}
        ]

        if hasattr(state.parsed, "modifications") and state.parsed.modifications:
            messages.append({
                "role": "user",
                "content": f"Modifications Applied:\n{state.parsed.modifications}"
            })

        # Provide the actual pandas code used for modifications if available
        if state.pandas_code:
            messages.append({
                "role": "user",
                "content": f"Pandas Code Used for Modification (Use this to understand exactly what changed):\n{state.pandas_code}"
            })

        response = self.model.invoke(messages)
        summary = response.content.strip()

        return {"summary": summary}

    def _route_after_extract_baseline(self, state: PredictionSubgraphState) -> str:
        """Route based on whether modifications exist to avoid redundant processing"""
        parsed = state.parsed
        
        # Check if modifications are actually present
        if parsed and hasattr(parsed, "modifications"):
            modifications = getattr(parsed, "modifications", [])
            
            # Only route to modification if there are actual modifications
            if modifications and any(mod for mod in modifications if mod):  # Check if any non-empty modifications
                return "modify_df"
        
        return "aggregator"

    def _build_graph(self):
        builder = StateGraph(state_schema=PredictionSubgraphState)
        # --- Core baseline agents ---
        builder.add_node("parse_query", self._parse_prediction_prompt_agent)
        builder.add_node("generate_sql", self._sql_baseline_agent)
        builder.add_node("execute_sql", self._execute_sql_baseline)
        builder.add_node("extract_baseline", self._extract_predicted_baseline)
        # --- Modification & prediction ---
        builder.add_node("modify_df", self._modify_baseline_agent)
        builder.add_node("predict_modifications", self._predict_modified_agent)
        # --- Aggregation & filtering ---
        builder.add_node("aggregator", self._building_level_aggregator)
        # --- Analysis & summary ---
        builder.add_node("analyzer", self._post_prediction_analyzer)
        builder.add_node("summarizer", self._summarization_agent)
        # --- Flow definition ---
        builder.set_entry_point("parse_query")
        builder.add_edge("parse_query", "generate_sql")
        builder.add_edge("generate_sql", "execute_sql")
        builder.add_edge("execute_sql", "extract_baseline")
        
        # Add conditional routing after extract_baseline
        builder.add_conditional_edges(
            "extract_baseline",
            self._route_after_extract_baseline,
            {
                "modify_df": "modify_df",
                "aggregator": "aggregator"
            }
        )
        
        builder.add_edge("modify_df", "predict_modifications")
        builder.add_edge("predict_modifications", "aggregator")
        builder.add_edge("aggregator", "analyzer")
        builder.add_edge("analyzer", "summarizer")
        builder.add_edge("summarizer", END)
        return builder.compile()

    def _format_as_teal_table(self, df: pd.DataFrame, title: str, description: str = None) -> str:
        """Format DataFrame as HTML table with teal styling"""
        import html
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
        description_safe = html.escape(description) if description else f"{rows:,} rows × {cols} columns"
        table_html_safe = str(table_html)
        
        return f"""
        <div class="teal-table-container mb-6">
            <div class="table-header">
                <h3 class="table-title">{title_safe}</h3>
                <span class="table-info">{description_safe}</span>
            </div>
            <div class="df-scroll-teal" style="padding: 1.5rem;">
                {table_html_safe}
            </div>
        </div>
        """
   
    def _format_mod_title(self, mod: dict, idx: int) -> str:
        """
        {'uWall': 0.4, 'HeatSet': 21} -> 'Retrofit Scenario #1: Wall U-Value → 0.40, Heating Setpoint → 21'
        """
        if not isinstance(mod, dict) or not mod:
            return f"Retrofit Scenario #{idx}"
            
        # Mapping for readable parameter names
        param_map = {
            'uWall': 'Wall U-Value',
            'uWindow': 'Window U-Value',
            'uRoof': 'Roof U-Value',
            'uGroundFloor': 'Ground Floor U-Value',
            'SHGCWindow': 'Window SHGC',
            'Infiltration': 'Infiltration Rate',
            'boilerEfficiency': 'Boiler Efficiency',
            'HeatSet': 'Heating Setpoint',
            'CoolSet': 'Cooling Setpoint',
            'equipDens': 'Equipment Density',
            'LightDens': 'Lighting Density',
            'NumberOfPeople': 'Occupancy',
            'formFactor': 'Form Factor',
            'widthToDepth': 'Width to Depth Ratio',
            'unitwwrNorth': 'WWR North',
            'unitwwrWest': 'WWR West',
            'unitwwrSouth': 'WWR South',
            'unitwwrEast': 'WWR East',
            'skyExposureNorth': 'Sky Exposure North',
            'skyExposureWest': 'Sky Exposure West',
            'skyExposureSouth': 'Sky Exposure South',
            'skyExposureEast': 'Sky Exposure East',
            'heatingEndUse': 'Heating Energy',
            'IOD': 'Indoor Overheating Degree'
        }
        
        parts = []
        for k, v in mod.items():
            # Get readable name or fallback to original key
            readable_name = param_map.get(k, k)
            
            try:
                if isinstance(v, (int, np.integer)):
                    parts.append(f"{readable_name} → {v:d}")
                elif isinstance(v, (float, np.floating)):
                    parts.append(f"{readable_name} → {v:.2f}")
                else:
                    parts.append(f"{readable_name} → {escape(str(v))}")
            except Exception:
                parts.append(f"{readable_name} → {escape(str(v))}")
                
        return f"Retrofit Scenario #{idx}: " + ", ".join(parts)

    def _df_block_html(self, title: str, df: pd.DataFrame) -> str:
        """
        One titled, scrollable table block using your .df-scroll CSS.
        """
        rows = 0 if df is None else len(df)
        if df is None:
            table_html = ""
        else:
            # Format numeric columns to 2 decimal places for display
            display_df = self._rename_columns_for_display(df)
            display_df = self._format_numeric_columns(display_df)
            table_html = display_df.to_html(index=False, border=0, classes="df-table")
        return f"""
        <div class="mb-6">
        <div class="flex items-center justify-between mb-2">
            <h3 class="font-semibold text-gray-800">{escape(title)}</h3>
            <span class="text-xs text-gray-500">rows: {rows:,}</span>
        </div>
        <div class="df-scroll">
            {table_html}
        </div>
        </div>
        """

    def _combine_df_blocks(self, blocks: list[str]) -> str:
        return f'<div class="space-y-6">{"".join(blocks)}</div>'
    @staticmethod
    def as_df(obj):
        # Already a DataFrame
        if isinstance(obj, pd.DataFrame):
            return obj

        # Unpack nested single-element wrappers like [[[...]]]
        while isinstance(obj, list) and len(obj) == 1:
            obj = obj[0]

        # Try converting array to 2D if it's 3D (e.g., shape (1, 1, 27))
        if isinstance(obj, np.ndarray) and obj.ndim == 3 and obj.shape[0] == 1 and obj.shape[1] == 1:
            obj = obj[0][0]

        # Final check: convert list of dicts or dict of columns
        try:
            return pd.DataFrame(obj)
        except Exception as e:
            raise ValueError(f"Cannot convert to DataFrame: {e} \nInput was: {repr(obj)[:300]}")
    


    def _get_pandas_code(self, final_state: dict) -> str:
        """Extract the actual pandas code used in the prediction process"""
        try:
            # First, try to get the real pandas code generated by the modify_baseline_agent
            pandas_code = final_state.get("pandas_code")
            if pandas_code and isinstance(pandas_code, str) and pandas_code.strip():
                # Add context and formatting to the real code
                formatted_code = []
                formatted_code.append("# ======= ACTUAL PANDAS CODE GENERATED BY PREDICTION TOOL =======")
                formatted_code.append("# This is the real code that was executed to modify building parameters")
                formatted_code.append("")
                formatted_code.append("import pandas as pd")
                formatted_code.append("import numpy as np")
                formatted_code.append("")
                formatted_code.append("# Original DataFrame loaded from database")
                formatted_code.append("# df = baseline_building_data")
                formatted_code.append("")
                formatted_code.append("# Generated modifications applied to the DataFrame:")
                formatted_code.append(pandas_code)
                formatted_code.append("")
                formatted_code.append("# The modified DataFrame was then used for MLP predictions")
                formatted_code.append("# predictions = mlp_model.predict(df)")
                
                return "\n".join(formatted_code)
            
            # Fallback: try to extract info from other parts of the state  
            original_query = final_state.get("query", "N/A")
            parsed_info = final_state.get("parsed", {})
            
            fallback_code = []
            fallback_code.append("# ======= PANDAS CODE (Reconstructed) =======")
            fallback_code.append(f"# Original query: {original_query}")
            fallback_code.append("")
            fallback_code.append("import pandas as pd")
            fallback_code.append("import numpy as np")
            fallback_code.append("")
            fallback_code.append("# 1. Load baseline building data")
            fallback_code.append("df = load_baseline_data()")
            fallback_code.append("")
            
            # Add modification info if available
            if isinstance(parsed_info, dict) and parsed_info:
                fallback_code.append("# 2. Apply building parameter modifications")
                for key, value in parsed_info.items():
                    if key != "query" and value is not None:
                        fallback_code.append(f"# {key}: {value}")
                fallback_code.append("# (Specific pandas modifications were generated by LLM)")
            else:
                fallback_code.append("# 2. Apply modifications (details not available)")
            
            fallback_code.append("")
            fallback_code.append("# 3. Run MLP model predictions")
            fallback_code.append("# predictions = mlp_model.predict(df)")
            fallback_code.append("")
            fallback_code.append("# Note: Actual generated pandas code not found in prediction state")
            
            return "\n".join(fallback_code)
            
        except Exception as e:
            return f"""# ======= PANDAS CODE ERROR =======
# Error extracting pandas code: {str(e)}

import pandas as pd
import numpy as np

# Unable to extract the actual pandas code generated during prediction
# This typically includes building parameter modifications like:
# df['uWall'] = 0.35
# df['uRoof'] = 0.25
# df['uWindow'] = 1.8
# etc.

# The modified DataFrame is then used for MLP model predictions
"""

    def _format_pandas_code(self, pandas_code: str) -> str:
        """Format pandas code in cyan table container (similar to SQL formatting)"""
        try:
            import html
            safe_code = html.escape(pandas_code)
            
            # Add basic syntax highlighting
            highlighted_code = safe_code.replace('import ', '<span style="color: #0066cc;">import </span>')
            highlighted_code = highlighted_code.replace('def ', '<span style="color: #cc0066;">def </span>')
            highlighted_code = highlighted_code.replace('# ', '<span style="color: #009900;"># </span>')
            highlighted_code = highlighted_code.replace('pd.', '<span style="color: #6600cc;">pd.</span>')
            highlighted_code = highlighted_code.replace('np.', '<span style="color: #6600cc;">np.</span>')
            
            return f'''
            <div class="teal-table-container">
                <div class="table-header">
                    <h3 class="table-title">🐍 Generated Pandas Code</h3>
                    <span class="table-info">Python code used for prediction processing</span>
                </div>
                <div class="df-scroll-teal">
                    <div class="p-4 bg-gray-900 text-gray-100 font-mono text-sm leading-relaxed overflow-auto">
                        <pre style="margin: 0; white-space: pre-wrap;">{highlighted_code}</pre>
                    </div>
                </div>
            </div>
            '''
        except Exception as e:
            return f'''
            <div class="teal-table-container">
                <div class="table-header">
                    <h3 class="table-title">🐍 Pandas Code</h3>
                    <span class="table-info">Code generation error</span>
                </div>
                <div class="df-scroll-teal">
                    <div class="p-4 text-red-600">
                        Error formatting pandas code: {str(e)}
                    </div>
                </div>
            </div>
            '''

    def _extract_building_characteristics(self, final_state: dict, data_type: str) -> pd.DataFrame:
        """Extract building characteristics (HeatSet, U-values, etc.) from prediction state"""
        try:
            building_char_cols = ['unit_id', 'building_id', 'area', 'HeatSet', 'uWall', 'uWindow', 'uRoof', 
                                'uGroundFloor', 'SHGCWindow', 'Infiltration', 'formFactor', 'widthToDepth',
                                'unitwwrNorth', 'unitwwrWest', 'unitwwrSouth', 'unitwwrEast',
                                'skyExposureNorth', 'skyExposureWest', 'skyExposureSouth', 'skyExposureEast',
                                'NumberOfPeople', 'LightDens', 'equipDens', 'boilerEfficiency', 'verticalBoundary']
            
            if data_type == "baseline":
                # Extract from baseline_df which contains original building characteristics
                baseline_df = final_state.get("baseline_df")
                if isinstance(baseline_df, pd.DataFrame) and not baseline_df.empty:
                    available_chars = [col for col in building_char_cols if col in baseline_df.columns]
                    return baseline_df[available_chars] if available_chars else pd.DataFrame()
                    
            elif data_type == "modified":
                # Extract from modification_results which contain modified building characteristics
                modification_results = final_state.get("modification_results", [])
                modified_building_chars = []
                
                for i, mod_result in enumerate(modification_results):
                    if hasattr(mod_result, 'modified_df'):
                        mod_df = mod_result.modified_df
                    elif isinstance(mod_result, dict) and 'modified_df' in mod_result:
                        mod_df = mod_result['modified_df']
                    else:
                        continue
                        
                    if isinstance(mod_df, pd.DataFrame) and not mod_df.empty:
                        available_chars = [col for col in building_char_cols if col in mod_df.columns]
                        if available_chars:
                            mod_chars = mod_df[available_chars].copy()
                            mod_chars['modification_scenario'] = i + 1  # Add scenario identifier
                            modified_building_chars.append(mod_chars)
                
                if modified_building_chars:
                    return pd.concat(modified_building_chars, ignore_index=True)
                    
            return pd.DataFrame()
            
        except Exception as e:
            print(f"Error extracting building characteristics: {e}")
            return pd.DataFrame()

    def _format_modified_data(self, modified_dfs: list, final_state: dict) -> str:
        """Format the modified dataframes that enter the MLP model"""
        try:
            # Extract the actual dataframes from modification_results, not the wrong parameter
            modification_results = final_state.get("modification_results", [])
            
            if not modification_results:
                return '''
                <div class="teal-table-container">
                    <div class="table-header">
                        <h3 class="table-title">Modified Data (MLP Input)</h3>
                        <span class="table-info">No modified data available</span>
                    </div>
                    <div class="df-scroll-teal">
                        <div class="p-4 text-gray-600">
                            No modified dataframes were generated for MLP model input.
                        </div>
                    </div>
                </div>
                '''
            
            blocks = []
            for i, mod_result in enumerate(modification_results):
                # Extract the modified_df that enters the MLP (not the prediction results)
                if hasattr(mod_result, 'modified_df'):
                    mod_df = mod_result.modified_df
                elif isinstance(mod_result, dict) and 'modified_df' in mod_result:
                    mod_df = mod_result['modified_df']
                else:
                    continue
                    
                if isinstance(mod_df, pd.DataFrame) and not mod_df.empty:
                    # Apply the same formatting as other tables
                    display_df = self._enhance_unit_id_display(mod_df)
                    display_df = self._rename_columns_for_display(display_df)
                    display_df = self._format_numeric_columns(display_df)
                    
                    table_html = display_df.to_html(classes="df-table", index=False, border=0, escape=False)
                    
                    # Add info about what modifications were applied (from pandas code if available)
                    modification_info = ""
                    pandas_code = final_state.get("pandas_code", "")
                    if pandas_code:
                        # Extract modification info from the pandas code
                        code_lines = [line.strip() for line in pandas_code.split('\n') if line.strip() and not line.startswith('#')]
                        if code_lines:
                            modification_info = f" - Applied {len(code_lines)} modifications"
                    
                    blocks.append(f'''
                        <div class="teal-table-container mb-4">
                            <div class="table-header">
                                <h3 class="table-title">MLP Input Dataset #{i+1}{modification_info}</h3>
                                <span class="table-info">{len(mod_df)} rows × {len(mod_df.columns)} columns - Pre-prediction data</span>
                            </div>
                            <div class="df-scroll-teal" style="padding: 1.5rem;">
                                {table_html}
                            </div>
                        </div>
                    ''')
            
            if blocks:
                pandas_code_preview = final_state.get("pandas_code", "No code available")[:200] + "..." if len(final_state.get("pandas_code", "")) > 200 else final_state.get("pandas_code", "No code available")
                
                header = f'''
                <div class="teal-table-container mb-4">
                    <div class="table-header">
                        <h3 class="table-title">🤖 MLP Model Input Data</h3>
                        <span class="table-info">Actual dataframes that were fed into the neural network</span>
                    </div>
                    <div class="df-scroll-teal">
                        <div class="p-4 text-gray-700">
                            <p><strong>Debug Information:</strong> These are the exact dataframes that entered the MLP model after parameter modifications.</p>
                            <p class="text-sm text-gray-600 mt-2"><strong>Applied Code Preview:</strong> <code>{pandas_code_preview}</code></p>
                            <p class="text-sm text-gray-500 mt-2">⚠️ This is the INPUT data to MLP, not the prediction results.</p>
                        </div>
                    </div>
                </div>
                '''
                return header + ''.join(blocks)
            else:
                return '''
                <div class="teal-table-container">
                    <div class="table-header">
                        <h3 class="table-title">Modified Data (MLP Input)</h3>
                        <span class="table-info">No valid data found</span>
                    </div>
                    <div class="df-scroll-teal">
                        <div class="p-4 text-gray-600">
                            Could not extract modified dataframes from modification results.
                        </div>
                    </div>
                </div>
                '''
                
        except Exception as e:
            return f'''
            <div class="teal-table-container">
                <div class="table-header">
                    <h3 class="table-title">Modified Data (MLP Input)</h3>
                    <span class="table-info">Error</span>
                </div>
                <div class="df-scroll-teal">
                    <div class="p-4 text-red-600">
                        Error formatting modified data: {str(e)}
                    </div>
                </div>
            </div>
            '''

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

    def _df_block_html_teal(self, title: str, df: pd.DataFrame) -> str:
        """
        Create a teal-themed table block matching the filtration tool styling.
        """
        rows = 0 if df is None or df.empty else len(df)
        cols = 0 if df is None or df.empty else len(df.columns)
        
        if df is None or df.empty:
            table_html = '<div class="p-4 text-gray-500 text-center">No data to display</div>'
        else:
            # Enhance unit ID display for zone-level data
            display_df = self._enhance_unit_id_display(df)
            table_html = display_df.to_html(
                classes="df-table",
                index=False,
                border=0,
                escape=False
            )
        
        return f"""
        <div class="teal-table-container mb-6">
            <div class="table-header">
                <h3 class="table-title">{escape(title)}</h3>
                <span class="table-info">{rows:,} rows × {cols} columns</span>
            </div>
            <div class="df-scroll-teal">
                {table_html}
            </div>
        </div>
        """

    def _combine_df_blocks_teal(self, blocks: list[str]) -> str:
        """Combine multiple teal table blocks"""
        return f'<div class="space-y-4">{"".join(blocks)}</div>'

# Add this debug wrapper to your prediction_tool.py run method to catch the issue:
    def _format_filter_description(self, pre_filters: Dict[str, str]) -> str:
        """Format pre_filters into a readable group description.
        
        Args:
            pre_filters: Dictionary of filters, e.g., {"uWindow": "< 1.5"}
            
        Returns:
            Formatted string like "uWindow < 1.5" or "All Buildings" if no filters
        """
        if not pre_filters:
            return "All Buildings"
        
        # Convert dict to readable format
        filter_parts = [f"{key} {value}" for key, value in pre_filters.items()]
        return ", ".join(filter_parts)
    
    def run(self, query: str, format: str = "html", filtered_unit_ids: Optional[List[str]] = None, filtered_building_ids: Optional[List[str]] = None) -> Any:
        print(f"🔍 PREDICTION TOOL DEBUG: Starting with query: '{query}', format: '{format}'")
        if filtered_unit_ids:
            print(f"🔍 PREDICTION TOOL DEBUG: Received {len(filtered_unit_ids)} filtered unit_ids: {filtered_unit_ids[:5]}...")
        if filtered_building_ids:
            print(f"🔍 PREDICTION TOOL DEBUG: Received {len(filtered_building_ids)} filtered building_ids: {filtered_building_ids[:5]}...")
        
        try:
            initial_state = PredictionSubgraphState(
                query=query, 
                filtered_unit_ids=filtered_unit_ids,
                filtered_building_ids=filtered_building_ids
            )
            final_state = self.prediction_graph.invoke(initial_state)
            print(f"🔍 PREDICTION TOOL DEBUG: Graph execution completed successfully")

            baseline_df = self.as_df(final_state.get("filtered_baseline_df"))
            
            raw = final_state.get("filtered_modified_df")
            if isinstance(raw, list):
                modified_dfs = [self.as_df(df) for df in raw if df is not None]
            elif raw is not None:
                modified_dfs = [self.as_df(raw)]
            else:
                modified_dfs = []

            # Get analysis summary
            analysis_output = final_state.get("analysis_output", {})
            summary_text = final_state.get("summary", "No summary generated.")
            
            # Extract filter group description for DataMapper
            parsed = final_state.get("parsed")
            if isinstance(parsed, dict):
                pre_filters = parsed.get("pre_filters", {})
            else:
                pre_filters = getattr(parsed, 'pre_filters', {}) if parsed else {}
            filter_group = self._format_filter_description(pre_filters)
            print(f"🔍 PREDICTION TOOL DEBUG: Filter group: '{filter_group}'")
            
            # Debug info removed to keep terminal clean
            print(f"🔍 PREDICTION TOOL DEBUG: baseline_df shape: {baseline_df.shape if baseline_df is not None else 'None'}")
            print(f"🔍 PREDICTION TOOL DEBUG: modified_dfs count: {len(modified_dfs)}")
            if modified_dfs:
                print(f"🔍 PREDICTION TOOL DEBUG: first modified_df shape: {modified_dfs[0].shape}")
            

            if format == "raw":
                result = {
                    "baseline_df": baseline_df,
                    "modified_df_list": modified_dfs,
                    "analysis_output": analysis_output,
                    "summary": summary_text,
                    # ✨ NEW: Include full unfiltered prediction state for smart data reuse
                    "full_prediction_state": final_state,
                    # ✨ NEW: Include building characteristics for correlation analysis
                    "baseline_building_characteristics": self._extract_building_characteristics(final_state, "baseline"),
                    "modified_building_characteristics": self._extract_building_characteristics(final_state, "modified"),
                    # ✨ NEW: Include filter_group for group comparison
                    "metadata": {
                        "filter_group": filter_group,
                        "pre_filters": pre_filters
                    }
                }
                print(f"🔍 PREDICTION TOOL DEBUG: Returning raw format, keys: {result.keys()}")
                return result

            if format == "summary":
                # Return summary text in assistant chat bubble format
                if summary_text and summary_text != "No summary generated.":
                    safe_summary = html.escape(str(summary_text)).replace('\n', '<br>')
                    result = f'''
                    <div class="chat-bubble-assistant">
                        <div class="flex items-center">
                            <div class="w-10 h-10 rounded-full bg-gradient-to-br from-teal-500 to-teal-600 flex items-center justify-center flex-shrink-0 mr-4">
                                <span class="text-white font-bold text-sm">AI</span>
                            </div>
                            <div class="flex-1">
                                <div class="text-lg leading-relaxed">
                                    {safe_summary}
                                </div>
                            </div>
                        </div>
                    </div>
                    '''
                    return result
                else:
                    result = '''
                    <div class="chat-bubble-assistant">
                        <div class="flex items-center">
                            <div class="w-10 h-10 rounded-full bg-gradient-to-br from-teal-500 to-teal-600 flex items-center justify-center flex-shrink-0 mr-4">
                                <span class="text-white font-bold text-sm">AI</span>
                            </div>
                            <div class="flex-1">
                                <div class="text-lg leading-relaxed text-gray-600">
                                    No summary was generated for this prediction.
                                </div>
                            </div>
                        </div>
                    </div>
                    '''
                    return result

            if format == "pandas_code":
                # Return pandas code used for data processing
                pandas_code = self._get_pandas_code(final_state)
                return self._format_pandas_code(pandas_code)
            
            if format == "modified_data":
                # Return the modified dataframes that enter the MLP model
                return self._format_modified_data(modified_dfs, final_state)
            

            # Default: return simple message since HTML generation moved to orchestrator
            print(f"🔍 PREDICTION TOOL DEBUG: HTML formats removed, use format='raw' for data")
            return f"Prediction completed. Use format='raw' to get data structure."
            
            # Old HTML generation code (now removed)
            if False:  # Disabled HTML generation
                result = """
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
                print(f"🔍 PREDICTION TOOL DEBUG: Returning no data message")
                return result

            # Build HTML result
            try:
                blocks = []
                
                # Add summary for HTML format but exclude it when format is table
                # Summary should appear in "Text Summary" view but not "Table View"
                if format != "table" and summary_text and summary_text != "No summary generated.":
                    safe_summary = html.escape(str(summary_text)).replace('\n', '<br>')
                    blocks.append(f"""
                        <div class="teal-table-container mb-4">
                        <div class="table-header">
                            <h3 class="table-title">Summary</h3>
                            <span class="table-info">Analysis Results</span>
                        </div>
                        <div class="df-scroll-teal">
                            <div class="p-4">
                            <div class="prose text-gray-700">
                                {safe_summary}
                            </div>
                            </div>
                        </div>
                        </div>
                        """)

                # Add baseline data if available
                if has_baseline_data:
                    # Use enhanced unit ID display for zone-level data
                    display_baseline_df = self._enhance_unit_id_display(baseline_df)
                    # Format numeric columns to 2 decimal places for display
                    display_baseline_df = self._rename_columns_for_display(display_baseline_df)
                    display_baseline_df = self._format_numeric_columns(display_baseline_df)
                    table_html = display_baseline_df.to_html(classes="df-table", index=False, border=0, escape=False)
                    blocks.append(f"""
                        <div class="teal-table-container mb-4">
                        <div class="table-header">
                            <h3 class="table-title">Baseline Data</h3>
                            <span class="table-info">{len(baseline_df)} rows × {len(baseline_df.columns)} columns</span>
                        </div>
                        <div class="df-scroll-teal" style="padding: 1.5rem;">
                            {table_html}
                        </div>
                        </div>
                        """)
                
                # Add modified data if available
                for i, mdf in enumerate(modified_dfs, start=1):
                    if isinstance(mdf, pd.DataFrame) and not mdf.empty:
                        # Use enhanced unit ID display for zone-level data
                        display_mdf = self._enhance_unit_id_display(mdf)
                        # Format numeric columns to 2 decimal places for display
                        display_mdf = self._rename_columns_for_display(display_mdf)
                        display_mdf = self._format_numeric_columns(display_mdf)
                        table_html = display_mdf.to_html(classes="df-table", index=False, border=0, escape=False)
                        blocks.append(f"""
                            <div class="teal-table-container mb-4">
                            <div class="table-header">
                                <h3 class="table-title">Modified Scenario #{i}</h3>
                                <span class="table-info">{len(mdf)} rows × {len(mdf.columns)} columns</span>
                            </div>
                            <div class="df-scroll-teal" style="padding: 1.5rem;">
                                {table_html}
                            </div>
                            </div>
                            """)

                # Combine all blocks
                result_html = '<div class="space-y-4">' + ''.join(blocks) + '</div>'
                return result_html
                
            except Exception as html_error:
                print(f"🔍 PREDICTION TOOL DEBUG: HTML formatting error: {html_error}")
                result = f"<div class='error'>Error formatting results: {str(html_error)}</div>"
                return result
                
        except Exception as main_error:
            print(f"🔍 PREDICTION TOOL DEBUG: Main execution error: {main_error}")
            import traceback
            traceback.print_exc()
            
            result = f"Prediction failed: {str(main_error)}"
            return result
