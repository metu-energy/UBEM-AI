import pandas as pd
import numpy as np
import torch
import os
import sys
from copy import deepcopy
import sklearn.preprocessing as preprocessing

# --- Configuration ---
DATA_DIR = "data"
MODELS_DIR = "ml_models"
OUTPUT_FILE = os.path.join(DATA_DIR, "final.csv")

# Model Paths (Hardcoded as per prediction_tool.py)
MODEL_HEAT_PATH = os.path.join(MODELS_DIR, "TEST_LOSS_0.10323864966630936_R2_TEST_0.9892807006835938.pt")
MODEL_IOD_PATH = os.path.join(MODELS_DIR, "TEST_LOSS_0.1282394677400589_R2_TEST_0.9836058616638184.pt")

# Features expected by the model
FEATURES = ['formFactor', 'widthToDepth', 'unitwwrNorth', 'unitwwrWest', 'unitwwrSouth', 'unitwwrEast',
            'skyExposureNorth', 'skyExposureWest', 'skyExposureSouth', 'skyExposureEast', 'HeatSet',
            'NumberOfPeople', 'LightDens', 'equipDens', 'uWall', 'uWindow', 'uRoof', 'uGroundFloor', 'SHGCWindow',
            'Infiltration', 'boilerEfficiency', 'verticalBoundary', 'heatingEndUse', 'IOD']

# Column Mapping from Ankara Baseline to Model Features
COLUMN_MAPPING = {
    'formFactor': 'formFactor',
    # widthToDepth is missing, will be merged
    'wwr_N': 'unitwwrNorth',
    'wwr_W': 'unitwwrWest',
    'wwr_S': 'unitwwrSouth',
    'wwr_E': 'unitwwrEast',
    'SE_N': 'skyExposureNorth',
    'SE_W': 'skyExposureWest',
    'SE_S': 'skyExposureSouth',
    'SE_E': 'skyExposureEast',
    'Theating': 'HeatSet',
    'PPL': 'NumberOfPeople',
    'LPD': 'LightDens',
    'EPD': 'equipDens',
    'u_Wall': 'uWall',
    'u_Window': 'uWindow',
    'u_Roof': 'uRoof',
    'u_GroundFloor': 'uGroundFloor',
    'SHGC': 'SHGCWindow',
    'infiltration': 'Infiltration',
    'nboiler': 'boilerEfficiency',
    'verticalPos': 'verticalBoundary',
    # heatingEndUse and IOD will be dummies
}

# --- Model Definition ---
class Model(torch.nn.Module):
    def __init__(self, s_in=13, s_out=1, layer_num=32, layer_size=16):
        super().__init__()
        self.in_layer = torch.nn.Linear(s_in, layer_size)
        self.hidden_layers = torch.nn.ModuleList([])
        for _ in range(layer_num - 2):
            self.hidden_layers.append(torch.nn.Linear(layer_size, layer_size))
        self.out1 = torch.nn.Linear(layer_size, 1)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        x = self.in_layer(x)
        x = self.relu(x)
        for layer in self.hidden_layers:
            x = layer(x)
            x = self.relu(x)
        y = self.out1(x)
        return y.squeeze()

# --- Helper Functions ---

def load_weather_data():
    """Loads weather metrics from Excel."""
    path = os.path.join(DATA_DIR, "weather_metrics.xlsx")
    print(f"Loading weather data from {path}...")
    try:
        return pd.read_excel(path, "Sayfa1")
    except Exception as e:
        print(f"Error loading weather data: {e}")
        sys.exit(1)

def add_climate_params(df, date, weather_data, task="heat"):
    """Injects climate parameters into the DataFrame (Method 2 for Inference)."""
    b = weather_data
    # Use string year matching
    idx_mask = b.isin([int(date)]).any(axis=1) # date is int here usually
    if idx_mask.sum() == 0:
        # Try string
        idx_mask = b.isin([str(date)]).any(axis=1)
    
    if idx_mask.sum() == 0:
        # Fallback for future years if necessary, but we expect 2020-2080 in xlsx
        # If not, we might need a backup strategy.
        # But for now, raise error.
        raise ValueError(f"Year {date} not found in weather metrics")
        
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

def add_climate_params_legacy(df, date):
    """Legacy method for scaler fitting (Method 1 from prediction_tool)."""
    climate_cols = ["Annual Sum Heating Degree Days", "Annual Sum Cooling Degree Days","Median Dry Bulb Temperature","Annual Average Dry Bulb Temperature", "Inter-quartile range of Dry Bulb Temperature", "Median Dew Point Temperature","Annual Average Dew Point Temperature","Inter-quartile range of Dew Point Temperature","Annual Average of Global Horizontal Irradiation","Inter-quartile range of Global Horizontal Irradiation","Annual Average of Direct Normal Irradiation","Inter-quartile range of Direct Normal Irradiation","Annual Average of Relative Humidity"]
    
    path = ""
    extra_cdd = 0.0
    if str(date) == "2020":
        path = os.path.join(DATA_DIR, "updated_AllV4_2020.csv")
        extra_cdd = 259.575
    elif str(date) == "2050":
        path = os.path.join(DATA_DIR, "updated_AllV4_2050.csv")
        extra_cdd = 596.925
    elif str(date) == "2080":
        path = os.path.join(DATA_DIR, "updated_AllV4_2080.csv")
        extra_cdd = 934.6
    else:
        # Fallback? No, logic depends on file presence
        raise ValueError(f"Invalid date for legacy params: {date}")

    # Read climate data
    # Note: prediction_tool uses default separator (likely ,) and decimal ","
    # We must ensure we can read it.
    try:
        b = pd.read_csv(path, decimal=",", usecols=climate_cols)
    except FileNotFoundError:
        print(f"Warning: Legacy file {path} not found. Skipping legacy param injection.")
        return df

    b["Annual Sum Cooling Degree Days"] = extra_cdd
    
    # Flatten and assign? prediction_tool: b = b.iloc[1, :].values.flatten().tolist()
    # It takes the SECOND row (index 1)?
    vals = b.iloc[1, :].values.flatten().tolist()
    
    for i in range(len(climate_cols)):
        # Assign scalar value to whole column
        df[climate_cols[i]] = vals[i]
        df[climate_cols[i]] = df[climate_cols[i]].astype("float")
        
    return df

def initialize_scalers():
    """Fits scalers using the original training data files (Method 1)."""
    print("Initializing scalers (this may take a moment)...")
    
    # Files to load for fitting
    files = ["2020_with_correct_uvalues.csv", "2050_with_correct_uvalues.csv", "2080_with_correct_uvalues.csv"]
    combined_data = []
    
    # Feature subset for reading (excludes climate cols which are added later)
    # Exclude heatingEndUse/IOD/verticalBoundary from reading if logic requires?
    # prediction_tool reads 'features' list columns.
    load_cols = [f for f in FEATURES if f not in ["heatingEndUse", "IOD"]] + ["heatingEndUse", "IOD"]
    # widthToDepth might be missing in 2020 csv? 
    # prediction_tool includes it in 'features' list line 249.
    # So 2020...csv MUST have widthToDepth.
    
    for fname in files:
        path = os.path.join(DATA_DIR, fname)
        year = fname.split("_")[0]
        try:
            d = pd.read_csv(path, usecols=load_cols, delimiter=",") # Explicit delimiter
            
            # Apply Legacy Climate Params
            d = add_climate_params_legacy(d, year)
            combined_data.append(d)
        except Exception as e:
            print(f"Error loading {fname} for scaling: {e}")
            continue

    if not combined_data:
        print("Error: No data loaded for scalers.")
        sys.exit(1)

    full_df = pd.concat(combined_data, ignore_index=True)
    
    scalers = {}
    iod_scaler = preprocessing.StandardScaler()
    heat_scaler = preprocessing.StandardScaler()
    
    for col in full_df.columns:
        if col in ["heatingEndUse", "IOD", "verticalBoundary"]:
            continue
            
        full_df[col] = full_df[col].astype(float)
        sc = preprocessing.StandardScaler()
        sc.fit(full_df[col].values.reshape(-1, 1))
        scalers[col] = sc
        
    # Fit Target Scalers
    iod_scaler.fit(full_df["IOD"].values.reshape(-1, 1))
    heat_scaler.fit(full_df["heatingEndUse"].values.reshape(-1, 1))
    
    print("Scalers initialized.")
    return scalers, heat_scaler, iod_scaler

def data_prep(df, scalers, heat_scaler, iod_scaler, task="heat"):
    """Prepares data for inference (scaling, encoding)."""
    df = df.copy()
    
    # Convert to float
    for col in df.columns:
        df[col] = df[col].astype(float)
        
    # Scale Features
    for col in df.columns:
        if col in ["heatingEndUse", "IOD", "verticalBoundary"]:
            continue
        if col in scalers:
            df[col] = scalers[col].transform(df[col].values.reshape(-1, 1))
            
    # Scale Targets (if present/dummy)
    df["IOD"] = iod_scaler.transform(df["IOD"].values.reshape(-1, 1))
    df["heatingEndUse"] = heat_scaler.transform(df["heatingEndUse"].values.reshape(-1, 1))
    
    # One-hot encoding for verticalBoundary
    expected_cols = [0.0, 1.0, 2.0]
    # Ensure verticalBoundary is float for matching
    df["verticalBoundary"] = df["verticalBoundary"].astype(float)
    
    # Get dummies
    dummies = pd.get_dummies(df["verticalBoundary"])
    # Reindex to ensure all columns exist
    for c in expected_cols:
        if c not in dummies.columns:
            dummies[c] = 0
    dummies = dummies[expected_cols]
    
    # Drop original and concat
    df.drop("verticalBoundary", inplace=True, axis=1)
    df = pd.concat([df, dummies], axis=1)
    
    # Select feature columns (exclude targets)
    target_cols = ['heatingEndUse', 'IOD']
    feature_cols = [c for c in df.columns if c not in target_cols]
    
    return df[feature_cols]

# --- Main Execution ---

def main():
    print("Starting Baseline Creation...")
    
    # 1. Load Data
    print("Loading Ankara Baseline (Corrected)...")
    try:
         baseline_df = pd.read_excel(os.path.join(DATA_DIR, "ankara_baseline_corrected.xlsx"))
    except Exception as e:
         print(f"Error loading ankara_baseline_corrected.xlsx: {e}")
         print("Attempting to use read_excel with engine='openpyxl' explicit")
         baseline_df = pd.read_excel(os.path.join(DATA_DIR, "ankara_baseline_corrected.xlsx"), engine='openpyxl')

    print("Loading Filtered Predictions (for widthToDepth, ConsDate, OBJECTID)...")
    # Load extra columns needed for final output
    extra_cols = ["building_id", "widthToDepth", "ConsDate", "OBJECTID", "parcelUBEM", "blockUBEM"]
    filtered_df = pd.read_csv(os.path.join(DATA_DIR, "filtered_with_predictions.csv"), usecols=extra_cols)
    filtered_df = filtered_df.drop_duplicates(subset=["building_id"])
    
    # 2. Merge widthToDepth
    print("Merging data...")
    merged_df = baseline_df.merge(filtered_df, on="building_id", how="left")
    
    # Check for missing widthToDepth
    missing_wd = merged_df["widthToDepth"].isna().sum()
    if missing_wd > 0:
        print(f"Warning: {missing_wd} rows missing widthToDepth. Filling with mean.")
        merged_df["widthToDepth"] = merged_df["widthToDepth"].fillna(merged_df["widthToDepth"].mean())
        
    # 3. Rename and Initialize Columns
    print("Preparing features...")
    for old_col, new_col in COLUMN_MAPPING.items():
        if old_col in merged_df.columns:
            merged_df.rename(columns={old_col: new_col}, inplace=True)
            
    # Add dummy targets
    merged_df["heatingEndUse"] = 0.0
    merged_df["IOD"] = 0.0
    
    # Ensure all features exist
    for feat in FEATURES:
        if feat not in merged_df.columns:
            print(f"Error: Missing feature column '{feat}'")
            # Handle specific known issues if any?
            # Based on mapping, we should be good.
            sys.exit(1)
            
    # 4. Initialize Scalers
    scalers, heat_scaler, iod_scaler = initialize_scalers()
    
    # 5. Load Models
    print("Loading Models...")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # Heat Model
    net_heat = Model(27, 1, 4, 64).to(device)
    net_heat.load_state_dict(torch.load(MODEL_HEAT_PATH, map_location=device))
    net_heat.eval()
    
    # IOD Model
    net_iod = Model(27, 1, 6, 64).to(device)
    net_iod.load_state_dict(torch.load(MODEL_IOD_PATH, map_location=device))
    net_iod.eval()
    
    # 6. Prediction Loop
    weather_data = load_weather_data()
    years = range(2020, 2085, 5) # 2020 to 2080
    
    # Prepare result dataframe - start with IDs
    # User requested features + predictions + extra cols
    # merged_df already has all features (renamed) and extra cols from filtered_df
    result_df = merged_df.copy()
    
    # We need to keep specific columns cleanly or just dump everything?
    # User listed specific columns to MERGE.
    # "building_id,parcelUBEM,blockUBEM,unit_id,verticalBoundary,formFactor,area,widthToDepth..."
    # merged_df has these (renamed).
    
    # Let's ensure we keep all feature columns + IDs + predictions + retrieved extras.
    # The 'result_df' will just be appended with predictions.
    
    # We need a clean feature dataframe for prediction
    # Filter only feature columns + targets
    id_cols = ["Unit_ID", "building_id", "area"]
    model_input_base = merged_df[FEATURES].copy()
    
    print("Running Predictions...")
    for year in years:
        print(f"Processing Year {year}...")
        
        # --- Heat Prediction ---
        try:
             df_heat = add_climate_params(model_input_base.copy(), year, weather_data, task="heat")
             X_heat_df = data_prep(df_heat, scalers, heat_scaler, iod_scaler, task="heat")
             
             X_heat = torch.tensor(X_heat_df.values.astype(np.float32)).to(device)
             with torch.no_grad():
                 y_heat = net_heat(X_heat).cpu().numpy().ravel()
                 
             # Inverse Scale
             y_heat = heat_scaler.inverse_transform(y_heat.reshape(-1, 1)).ravel()
             y_heat[y_heat < 0] = 0
             
             result_df[f"{year}_heat"] = y_heat
        except Exception as e:
             print(f"Error predicting heat for {year}: {e}")
             result_df[f"{year}_heat"] = 0.0

        # --- IOD Prediction ---
        try:
            df_iod = add_climate_params(model_input_base.copy(), year, weather_data, task="iod")
            X_iod_df = data_prep(df_iod, scalers, heat_scaler, iod_scaler, task="iod")
            
            X_iod = torch.tensor(X_iod_df.values.astype(np.float32)).to(device)
            with torch.no_grad():
                y_iod = net_iod(X_iod).cpu().numpy().ravel()
                
            # Inverse Scale
            y_iod = iod_scaler.inverse_transform(y_iod.reshape(-1, 1)).ravel()
            y_iod[y_iod < 0] = 0
            
            result_df[f"{year}_iod"] = y_iod
        except Exception as e:
             print(f"Error predicting IOD for {year}: {e}")
             result_df[f"{year}_iod"] = 0.0
        
    # 7. Add other required columns for the database
    # merged_df already had function, ConsDate, etc.
    # result_df is a copy of merged_df, so it has them too.
    
    # Rename Unit_ID to unit_id if not already done (it wasn't in mapping)
    if "Unit_ID" in result_df.columns:
        result_df.rename(columns={"Unit_ID": "unit_id"}, inplace=True)
    
    # --- APPEND MISSING BUILDINGS ---
    missing_ids = ["3_5", "3_9", "13_0", "31_7", "31_17", "34_4"]
    print(f"Appending missing buildings: {missing_ids}")
    
    try:
        # Re-load filtered_df with ALL columns to ensure we get predictions etc.
        # We previously loaded it with usecols. Need full load now.
        full_filtered = pd.read_csv(os.path.join(DATA_DIR, "filtered_with_predictions.csv"))
        
        # Filter for missing IDs
        missing_rows = full_filtered[full_filtered['building_id'].isin(missing_ids)].copy()
        
        if not missing_rows.empty:
            print(f"Found {len(missing_rows)} rows for missing buildings.")
            # Align columns if necessary. 
            # We verified uWall etc match. 
            # Concatenate
            # Ensure result_df has same columns or similar
            # Pandas concat aligns on column names.
            result_df = pd.concat([result_df, missing_rows], ignore_index=True)
        else:
            print("Warning: No rows found for the specified missing building IDs in filtered_with_predictions.csv")
            
    except Exception as e:
        print(f"Error appending missing buildings: {e}")

    # 8. Save
    print(f"Saving results to {OUTPUT_FILE}...")
    result_df.to_csv(OUTPUT_FILE, index=False)
    print("Done!")

if __name__ == "__main__":
    main()
