# tools/database_manager.py

import logging
from sqlalchemy import create_engine, text, inspect, MetaData, Table
from sqlalchemy.exc import SQLAlchemyError
import uuid

class DatabaseManager:
    """
    Manages the lifecycle of session-specific databases.
    It creates a temporary 'session' database for each new conversation
    by copying a permanent 'baseline' database.
    """
    def __init__(self, baseline_db_config: dict):
        self.baseline_config = baseline_db_config
        self.baseline_db_name = baseline_db_config['database']
        self.db_type = baseline_db_config['db_type']
        self.user = baseline_db_config['user']
        self.password = baseline_db_config['password']
        self.host = baseline_db_config['host']
        
        admin_uri = f"{self.db_type}://{self.user}:{self.password}@{self.host}"
        socket_path = "/var/run/mysqld/mysqld.sock"
        self.admin_engine = create_engine(admin_uri, connect_args={"unix_socket": socket_path}, pool_pre_ping=True, pool_recycle=3600)
        logging.info("DatabaseManager initialized.")

    def create_session_db(self) -> dict | None:
        """
        Creates a new, temporary database for a user session.
        """
        session_db_name = f"session_{str(uuid.uuid4()).replace('-', '_')}"
        logging.info(f"Creating new session database: {session_db_name}")

        try:
            with self.admin_engine.connect() as connection:
                connection.execute(text(f"CREATE DATABASE {session_db_name}"))
            
            self._copy_data(self.baseline_db_name, session_db_name)

            session_config = self.baseline_config.copy()
            session_config['database'] = session_db_name
            return session_config

        except Exception as e:
            logging.error(f"Failed to create session database: {e}")
            self.cleanup_session_db(session_db_name) # Attempt cleanup on failure
            return None

    def _copy_data(self, source_db: str, target_db: str):
        """
        Copies all tables and data from a source database to a target database,
        respecting foreign key constraints.
        """
        logging.info(f"Starting data copy from '{source_db}' to '{target_db}'...")
        
        source_uri = f"{self.db_type}://{self.user}:{self.password}@{self.host}/{source_db}"
        target_uri = f"{self.db_type}://{self.user}:{self.password}@{self.host}/{target_db}"
       
        socket_path = "/var/run/mysqld/mysqld.sock"
        source_engine = create_engine(
            source_uri,
            connect_args={"unix_socket": socket_path}
        )
        target_engine = create_engine(
            target_uri,
            connect_args={"unix_socket": socket_path}
        )
        
        try:
            meta = MetaData()
            
            # Reflect tables from source to get their structure and dependencies
            meta.reflect(bind=source_engine)
            
            # Create all tables in the target database
            meta.create_all(bind=target_engine)
            logging.info(f"Successfully created {len(meta.tables)} tables in '{target_db}'.")

            with target_engine.connect() as target_conn:
                with source_engine.connect() as source_conn:
                    # *** THE FIX IS HERE ***
                    # Iterate through tables in an order that respects foreign keys
                    for table in meta.sorted_tables:
                        
                        # Fetch all data from the source table
                        result_proxy = source_conn.execute(table.select())
                        data_as_dicts = [row._asdict() for row in result_proxy.fetchall()]
                        
                        if data_as_dicts:
                            # Pass the list of dictionaries to the insert statement
                            # The target table object is retrieved directly from the meta object
                            target_conn.execute(table.insert(), data_as_dicts)
                
                target_conn.commit()
            logging.info(f"Successfully copied data for {len(meta.tables)} tables.")

        except Exception as e:
            logging.error(f"An error occurred during data copy: {e}")
            raise

    def cleanup_session_db(self, session_db_name: str):
        """
        Drops a session database to clean up resources.
        """
        if not session_db_name:
            return
        logging.info(f"Cleaning up session database: {session_db_name}")
        try:
            with self.admin_engine.connect() as connection:
                connection.execute(text(f"DROP DATABASE IF EXISTS {session_db_name}"))
            logging.info(f"Successfully dropped database '{session_db_name}'.")
        except SQLAlchemyError as e:
            logging.error(f"Failed to drop session database '{session_db_name}': {e}")
