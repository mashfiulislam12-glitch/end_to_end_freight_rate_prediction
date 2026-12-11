import os
import sys
import pandas as pd
from src.exception import CustomException
from src.logger import logging
from src.constants import SQL_QUERY,TARGET_COLUMN
from src.utils.sql_connection import read_database
from src.entity.artifact_entity import DATA_INGESTION_ARTIFACT
from src.entity.config_entity import DATA_INGESTION_CONFIG


class DataIngestion():
    def __init__(self,data_ingestion_config:DATA_INGESTION_CONFIG):
        self.data_ingsetion_config=data_ingestion_config

    def read_sql_data(self)->pd.DataFrame:
        try:
            logging.info('fetching data from database')
            query=SQL_QUERY
            df=read_database(query)
            data_file_path=self.data_ingsetion_config.raw_data_file_path
            os.makedirs(os.path.dirname(data_file_path),exist_ok=True)
            df.to_csv(data_file_path,index=False)
            logging.info('data successfully saved to file')
            return df
        except Exception as e:
            raise CustomException(e,sys)

    def train_test_split(self,df:pd.DataFrame) ->DATA_INGESTION_ARTIFACT:
        try:
            logging.info('spliting data')
            df=df.sort_values('date')
            n=int(len(df)*0.8)

            train_data=df.iloc[:n]
            test_data=df.iloc[n:]

            train_file_path=self.data_ingsetion_config.train_data_file_path
            test_file_path=self.data_ingsetion_config.test_data_file_path
            os.makedirs(os.path.dirname(train_file_path),exist_ok=True)
            os.makedirs(os.path.dirname(test_file_path),exist_ok=True)
            train_data.to_csv(train_file_path,index=False)
            test_data.to_csv(test_file_path,index=False)

            data_ingestion_artifact=DATA_INGESTION_ARTIFACT(
                train_file_path=train_file_path,
                test_file_path=test_file_path
            )
            logging.info('train and test data saved')
            return data_ingestion_artifact
        except Exception as e:
            raise CustomException(e,sys)

    def initiate_data_ingestion(self):
        try:
            df=self.read_sql_data()
            data_ingestion_artifact=self.train_test_split(df)
            logging.info('data ingestion successfull')
            return data_ingestion_artifact
        except Exception as e:
            raise CustomException(e,sys)

if __name__=='__main__':
    data_ingestion_config=DATA_INGESTION_CONFIG()
    dataingetion=DataIngestion(data_ingestion_config)
    dataingetion.initiate_data_ingestion()
    