import os
import sys
import pandas as pd
from src.logger import logging
from src.exception import CustomException
from sqlalchemy import create_engine
from dotenv import load_dotenv

load_dotenv()

def read_database(sql_query:str) -> pd.DataFrame:
    logging.info('loading data from postgresql')
    try:
        user=os.getenv('DB_USER')
        password=os.getenv('DB_PASSWORD')
        host=os.getenv('DB_HOST')
        port=os.getenv('DB_PORT')
        db_name=os.getenv('DB_NAME')

        connection_url=f'postgresql+psycopg2://{user}:{password}@{host}:{port}/{db_name}'

        engine=create_engine(connection_url)

        with engine.connect() as conn:
            df=pd.read_sql_query(sql_query,conn)
        logging.info('data successfully fetched from database')
        return df
    except Exception as e:
        raise CustomException(e,sys)