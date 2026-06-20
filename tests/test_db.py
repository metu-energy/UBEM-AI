import mysql.connector
import pandas as pd
from dotenv import load_dotenv
load_dotenv()
DB_CONFIG = {
    "host": DB_HOST,
    "user": DB_USER,
    "password": DB_PASSWORD,
    "database": DB_NAME,
}

conn = mysql.connector.connect(
    host=DB_HOST,
    user=DB_USER,
    password=DB_PASSWORD,
    database=DB_NAME
)

query = "SELECT * FROM baseline LIMIT 5;"
df = pd.read_sql(query, conn)
print(df.head())