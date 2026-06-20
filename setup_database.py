# setup_database.py

import pandas as pd
from sqlalchemy import create_engine, text
import logging
import os

from dotenv import load_dotenv
load_dotenv()

# --- Configuration ---
# Use the same configuration as your app.py to ensure consistency.
DB_CONFIG = {
    "host": os.getenv("DB_HOST"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "database": os.getenv("DB_NAME"),
    "db_type": os.getenv("DB_TYPE") 
}
CSV_FILE_PATH = "data/final.csv"
TABLE_NAME = "baseline"

# Configure logging to see progress and errors
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def setup_baseline_database():
    """
    Creates the baseline database and populates it with data from a CSV file.
    This is a one-time setup script.
    """
    try:
        # --- CONFIG: The Socket Path ---
        socket_path = "/var/run/mysqld/mysqld.sock"
        
        # Base URI (No database, no socket in the string)
        base_uri = (
            f"{DB_CONFIG['db_type']}://"
            f"{DB_CONFIG['user']}:{DB_CONFIG['password']}@localhost"
        )

        # --- Step 1: Connect to the MySQL server ---
        # We pass the socket directly to PyMySQL using connect_args
        admin_engine = create_engine(
            base_uri, 
            connect_args={"unix_socket": socket_path}
        )

        # --- Step 2: Create the new database ---
        with admin_engine.connect() as conn:
            conn.execute(text(f"DROP DATABASE IF EXISTS {DB_CONFIG['database']}"))
            conn.execute(text(f"CREATE DATABASE {DB_CONFIG['database']}"))
            conn.commit()
            logging.info(f"Database '{DB_CONFIG['database']}' created successfully.")

        # --- Step 3: Connect to the newly created database ---
        db_uri = f"{base_uri}/{DB_CONFIG['database']}"
        db_engine = create_engine(
            db_uri, 
            connect_args={"unix_socket": socket_path}
        )

        # --- Step 4: Read the CSV and upload it to a new table ---
        logging.info(f"Reading data from '{CSV_FILE_PATH}'...")
        df = pd.read_csv(CSV_FILE_PATH)
        logging.info(f"Uploading {len(df)} rows to table '{TABLE_NAME}' in database '{DB_CONFIG['database']}'...")
        
        df.to_sql(TABLE_NAME, con=db_engine, if_exists="replace", index=False)
        
        logging.info("Database setup complete. The 'baseline' table has been created and populated.")

    except FileNotFoundError:
        logging.error(f"Error: The file '{CSV_FILE_PATH}' was not found.")
    except Exception as e:
        logging.error(f"An error occurred during database setup: {e}")

if __name__ == "__main__":
    setup_baseline_database()
