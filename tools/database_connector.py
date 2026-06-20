# tools/database_connector.py

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
import logging

class DatabaseConnector:
    """
    Manages the connection to the database and executes queries.
    """
    def __init__(self, db_config: dict):
        try:
            db_uri = (
                f"{db_config['db_type']}://"
                f"{db_config['user']}:{db_config['password']}@"
                f"{db_config['host']}/{db_config['database']}"
            )
            socket_path = "/var/run/mysqld/mysqld.sock"
            self.engine = create_engine(db_uri, connect_args={"unix_socket": socket_path}, pool_pre_ping=True, pool_recycle=3600)
            logging.info("DatabaseConnector initialized successfully.")
        except KeyError as e:
            logging.error(f"Missing key in db_config: {e}")
            raise
        except Exception as e:
            logging.error(f"Failed to create database engine: {e}")
            raise

    def execute_query(self, query: str) -> pd.DataFrame:
        """
        Executes a SQL query and returns the result as a pandas DataFrame.
        Returns an empty DataFrame on failure.
        """
        if not query:
            logging.warning("Received an empty query.")
            return pd.DataFrame()

        try:
            with self.engine.connect() as connection:
                df = pd.read_sql_query(text(query), connection)
                logging.info(f"Query executed successfully. Returned shape: {df.shape}")
                return df
        except SQLAlchemyError as e:
            logging.error(f"Database query failed: {e}\nQuery: {query}")
            return pd.DataFrame()
        except Exception as e:
            logging.error(f"An unexpected error occurred during query execution: {e}")
            return pd.DataFrame()
