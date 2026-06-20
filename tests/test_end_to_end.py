
import pandas as pd
import sys
import os
from unittest.mock import MagicMock
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add the directory to path so we can import tools
sys.path.append('/home/icevik/Desktop/ubem-chat/flask-server/tools')
sys.path.append('/home/icevik/Desktop/ubem-chat/flask-server')
sys.path.append('/home/icevik/Desktop/ubem-chat/flask-server/llm')

from data_mapper import DataMapper
from tools.data_analysis_tool import DataAnalysisTool
from tools.prediction_tool import PredictionTool
from llm.llm_manager import llm_manager
from sqlalchemy import create_engine, text

def test_end_to_end():
    print("🧪 Testing End-to-End Logic with REAL PredictionTool...")
    mapper = DataMapper()
    
    # ---------------------------------------------------------
    # Setup: Real LLM and DB Connection
    # ---------------------------------------------------------
    
    # Get Real LLM
    try:
        llm = llm_manager.get_default_llm()
        print("✅ LLM Initialized")
    except Exception as e:
        print(f"❌ LLM Initialization Failed: {e}")
        return

    # Construct DB Connection String
    db_host = os.getenv("DB_HOST", "localhost")
    db_user = os.getenv("DB_USER", "postgres")
    db_password = os.getenv("DB_PASSWORD", "postgres")
    db_name = os.getenv("DB_NAME", "ubem_db")
    db_type = os.getenv("DB_TYPE", "postgresql")
    
    db_connection_string = f"{db_type}://{db_user}:{db_password}@{db_host}/{db_name}"
    print(f"   Connecting to DB: {db_name} at {db_host}")
    
    # Get some unit_ids to limit the scope (for speed)
    filtered_unit_ids = []
    table_name = "baseline"
    try:
        engine = create_engine(db_connection_string)
        with engine.connect() as conn:
            # Find table name
            if 'mysql' in db_type:
                result = conn.execute(text("SHOW TABLES"))
            else:
                result = conn.execute(text("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"))
            tables = [row[0] for row in result]
            
            if 'baseline' in tables: table_name = 'baseline'
            elif 'ubem_data' in tables: table_name = 'ubem_data'
            elif len(tables) > 0: table_name = tables[0]
            
            print(f"   Using table: {table_name}")
            
            # Get 5 unit_ids
            # Assuming 'unit_id' column exists. If not, we might fail here.
            try:
                result = conn.execute(text(f"SELECT unit_id FROM {table_name} LIMIT 5"))
                filtered_unit_ids = [row[0] for row in result]
                print(f"   Fetched {len(filtered_unit_ids)} unit_ids for testing: {filtered_unit_ids}")
            except Exception as e:
                print(f"⚠️ Could not fetch unit_ids: {e}. Running without filters (might be slow/fail).")
                
    except Exception as e:
        print(f"⚠️ DB Connection Failed: {e}")
        return

    # ---------------------------------------------------------
    # Test 1: Run Real Prediction Tool
    # ---------------------------------------------------------
    print("\n1️⃣ Running Prediction Tool (Real)")
    
    try:
        tool = PredictionTool(llm, db_connection_string)
        
        query = "make all fo the zones ts825 compatible and predict iod and qheating for all years"
        print(f"   Query: {query}")
        
        result = tool.run(
            query=query,
            format="raw", # Request raw data dictionary
            filtered_unit_ids=filtered_unit_ids, # Use fetched IDs
            filtered_building_ids=[]
        )
        
        if isinstance(result, dict):
            print("✅ Prediction Tool Run Successful (Returned Dict)")
            
            # Register with DataMapper
            mapper.register_tool_output("predict", result, {"query": query})
            
            # Retrieve for Analysis
            analysis_df = mapper.get_data_for_analysis()
            print(f"   Analysis DF Shape: {analysis_df.shape}")
            print(f"   Analysis DF Columns: {list(analysis_df.columns)}")
            
            # Check for expected columns
            expected_cols = ['2050_heat', '2050_iod', 'uWall', 'scenario']
            found_cols = [c for c in expected_cols if c in analysis_df.columns]
            print(f"   Found expected columns: {found_cols}")
            
            # ---------------------------------------------------------
            # Test 2: Run Data Analysis Tools
            # ---------------------------------------------------------
            print("\n2️⃣ Running Data Analysis Tools")
            
            # Mock Orchestrator to hold the real mapper
            mock_orchestrator = MagicMock()
            mock_orchestrator.data_mapper = mapper
            
            # Pass LLM and Orchestrator
            analysis_tool = DataAnalysisTool(llm, mock_orchestrator)
            
            # 2.1 Summary Stats
            print("\n   --- Summary Stats ---")
            stats = analysis_tool.calculate_summary_stats(
                target_variables=['2050_heat', '2050_iod'], 
                specific_scenarios=None # All scenarios
            )
            print(f"   Stats Result Keys: {stats.keys()}")
            if 'comparison' in stats:
                print("   Comparison Data Found")
                # Print a bit of it
                print(f"   Comparison: {stats['comparison']}")
                
            if 'scenarios' in stats:
                print("\n   Detailed Scenario Stats Found:")
                for scenario_name, scenario_data in stats['scenarios'].items():
                    print(f"   --- {scenario_name} ---")
                    for var, metrics in scenario_data.items():
                        print(f"      {var}: Mean={metrics.get('mean'):.2f}, Std={metrics.get('std'):.2f}, Min={metrics.get('min'):.2f}, Max={metrics.get('max'):.2f}")
            else:
                print(f"   No comparison data found. Keys: {stats.keys()}")
            
            # 2.2 Rank Buildings
            print("\n   --- Rank Buildings ---")
            # We need to know if we have building_id
            if 'building_id' in analysis_df.columns:
                ranking = analysis_tool.rank_buildings(
                    target_variable='2050_heat',
                    order='desc', # Corrected argument name
                    top_n=5
                )
                print(f"   Ranking Result: {ranking}")
            else:
                print("   Skipping Ranking: No building_id column")
                
        else:
            print(f"❌ Prediction Tool Failed: {result}")

    except Exception as e:
        print(f"❌ Test Failed with Exception: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_end_to_end()
