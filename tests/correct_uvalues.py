import pandas as pd
import os
import sys

# Configuration
DATA_DIR = "data"
BASELINE_FILE = os.path.join(DATA_DIR, "ankara_baseline.xlsx")
UPDATE_FILE = os.path.join(DATA_DIR, "NEWUPDATED_unit_performance_with_variables_ilkim_2.csv")
OUTPUT_FILE = os.path.join(DATA_DIR, "ankara_baseline_corrected.xlsx")

def get_building_id_from_unit_id(unit_id):
    """
    Extracts building_id from unit_id string based on user logic:
    Example: unit_id = '9_8_3_1_res'
    Split: ['9', '8', '3', '1', 'res']
    First two numbers: '9', '8'
    Flip them: '8_9'
    """
    parts = str(unit_id).split('_')
    if len(parts) >= 2:
        # User logic: take first two, flip them.
        p1 = parts[0]
        p2 = parts[1]
        return f"{p2}_{p1}"
    return None

def main():
    print("Starting U-value correction...")

    # 1. Load Update Data
    print(f"Loading update file: {UPDATE_FILE}")
    try:
        # Using semicolon delimiter as seen in file inspection
        df_update = pd.read_csv(UPDATE_FILE, sep=';')
    except Exception as e:
        print(f"Error loading update file: {e}")
        sys.exit(1)

    # 2. Filter for Year 2020 and Version 9
    print("Filtering for Year=2020, Version=9...")
    df_filtered = df_update[(df_update['Year'] == 2020) & (df_update['Version'] == 9)].copy()
    
    if df_filtered.empty:
        print("Warning: No records found for Year=2020 and Version=9. Check data.")
        sys.exit(1)

    # 3. Create Lookup Dictionary: building_id -> {u_Wall, u_Window, u_Roof, u_GroundFloor}
    print("Creating U-value lookup...")
    u_value_map = {}
    
    # Check column names
    # Expected: u_Wall, u_Window, u_Roof, u_GroundFloor
    # Based on Step 198: u_Wall, u_Window, u_Roof, u_GroundFloor exist.
    
    for _, row in df_filtered.iterrows():
        unit_id = row['unit_id']
        b_id = get_building_id_from_unit_id(unit_id)
        
        if b_id:
            # Storing the u-values. 
            # Note: Multiple units might map to same building_id? 
            # User implies building-level matching. We assume first match or consistent values per building.
            # We'll just overwrite if duplicates, assuming they are same for the building 
            # or taking the last one found.
            u_value_map[b_id] = {
                'u_Wall': row['u_Wall'],
                'u_Window': row['u_Window'],
                'u_Roof': row['u_Roof'],
                'u_GroundFloor': row['u_GroundFloor']
            }
            
    print(f"Created lookup for {len(u_value_map)} buildings.")

    # 4. Load Baseline Data
    print(f"Loading baseline file: {BASELINE_FILE}")
    try:
        df_base = pd.read_excel(BASELINE_FILE, engine='openpyxl')
    except Exception as e:
        print(f"Error loading baseline file: {e}")
        sys.exit(1)

    # 5. Apply Updates
    print("Updating U-values...")
    update_count = 0
    missing_lookup = 0
    
    # Iterate and update
    # We'll use a loop or apply. Loop is safer for debugging logic.
    
    for idx, row in df_base.iterrows():
        b_id = str(row['building_id'])
        v_pos = row['verticalPos']
        
        # 5a. Update from Lookup
        if b_id in u_value_map:
            vals = u_value_map[b_id]
            df_base.at[idx, 'u_Wall'] = vals['u_Wall']
            df_base.at[idx, 'u_Window'] = vals['u_Window']
            
            # We set Roof/Ground from lookup first? 
            # User said: "paste them [u-values] to ankara_baseline... After that we should correct u-ground and u-roof."
            # So first we take the values from the update CSV.
            df_base.at[idx, 'u_Roof'] = vals['u_Roof']
            df_base.at[idx, 'u_GroundFloor'] = vals['u_GroundFloor']
            
            update_count += 1
        else:
            missing_lookup += 1
            # Keep original values if no update found? User didn't specify. Assuming keep.
            
        # 5b. Apply Vertical Boundary Logic
        # "Uroof are 0 where verticalboundary are 0 and 1." -> verticalPos is usually 0, 1, 2?
        # "U-groundfloor are 0 where verticalboundary are 1 and 2."
        
        # Let's clarify specific checks.
        # If v_pos is 0 or 1 => u_Roof = 0
        if v_pos in [0, 1]:
            df_base.at[idx, 'u_Roof'] = 0.0
            
        # If v_pos is 1 or 2 => u_GroundFloor = 0
        if v_pos in [1, 2]:
            df_base.at[idx, 'u_GroundFloor'] = 0.0

    print(f"Updated {update_count} rows from lookup.")
    print(f"Missing lookup for {missing_lookup} rows (kept original u-values but applied boundary logic).")

    # 6. Save Output
    print(f"Saving to {OUTPUT_FILE}...")
    df_base.to_excel(OUTPUT_FILE, index=False)
    print("Done.")

if __name__ == "__main__":
    main()
