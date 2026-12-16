import sys
import os
import json
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from src.exception import CustomException
from src.logger import logging
from src.constants import SCHEMA_PATH
from src.utils.main_utils import read_yaml_file,write_yaml_file
from src.entity.artifact_entity import DATA_INGESTION_ARTIFACT,DATA_VALIDATION_ARTIFACT
from src.entity.config_entity import DATA_VALIDATION_CONFIG,DATA_INGESTION_CONFIG


class DataValidation:
    def __init__(self,data_validation_config:DATA_VALIDATION_CONFIG,
                 data_ingestion_artifact:DATA_INGESTION_ARTIFACT,
                 ):
        self.data_validation_config=data_validation_config
        self.data_ingestion_artifact=data_ingestion_artifact
        self.schema_config=read_yaml_file(SCHEMA_PATH)

    def validate_number_of_columns(self,df:pd.DataFrame):
        try:
            status= len(df.columns)==len(self.schema_config['columns'])
            logging.info(f'is required data present{status}')
            return status
        except Exception as e:
            raise CustomException(e,sys)

    def is_column_exist(self,df:pd.DataFrame)->bool:
        try:
            data_frame_cols=df.columns
            missing_cols=[]

            for column in self.schema_config['only_columns']:
                if column not in data_frame_cols:
                    missing_cols.append(column)

            if len(missing_cols)>0:
                logging.info(f'missing column: {missing_cols}')

            return False if len(missing_cols)>0 else True
        except Exception as e:
            raise CustomException(e,sys)
        
    @staticmethod
    def read_data(file_path) -> pd.DataFrame:
        try:
            return pd.read_csv(file_path)
        except Exception as e:
            raise CustomException(e, sys)

    def detect_dataset_drift(self,ref_df:pd.DataFrame,curr_df:pd.DataFrame)->bool:
        try:
            report=Report([DataDriftPreset()])
            my_eval=report.run(curr_df,ref_df)
            report_dict=my_eval.dict()

            write_yaml_file(file_path=self.data_validation_config.drift_report_file_path,content=report_dict)

            drift_summary = report_dict["metrics"][0]["value"]
            n_features = drift_summary["count"]
            n_drifted_features = drift_summary["share"]
            drift_status = n_drifted_features > 0.5

            logging.info(f"{n_drifted_features}/{n_features} drift detected.")

            return drift_status
        except Exception as e:
            raise CustomException(e,sys)

    def initiate_data_validation(self) -> DATA_VALIDATION_ARTIFACT:
            try:
                validation_error_msg = ""
                logging.info("Starting data validation")
                train_df, test_df = (
                    DataValidation.read_data(file_path=self.data_ingestion_artifact.train_file_path),
                    DataValidation.read_data(file_path=self.data_ingestion_artifact.test_file_path)
                )
    
                status = self.validate_number_of_columns(df=train_df)
                logging.info(f"All required columns present in training dataframe: {status}")
                if not status:
                    validation_error_msg += "Columns are missing in training dataframe."
    
                status = self.validate_number_of_columns(df=test_df)
                logging.info(f"All required columns present in testing dataframe: {status}")
                if not status:
                    validation_error_msg += "Columns are missing in test dataframe."
    
                status = self.is_column_exist(df=train_df)
                if not status:
                    validation_error_msg += "Columns are missing in training dataframe."
    
                status = self.is_column_exist(df=test_df)
                if not status:
                    validation_error_msg += "Columns are missing in test dataframe."
    
                validation_status = len(validation_error_msg) == 0
                drift_status = False

                if validation_status:
                    drift_status = self.detect_dataset_drift(train_df, test_df)
                    if drift_status:
                        logging.info("Drift detected.")
                        validation_error_msg = "Drift detected"
                    else:
                        validation_error_msg = "Drift not detected"
                else:
                    logging.info(f"Validation_error: {validation_error_msg}")

                validation_status = validation_status and not drift_status
                data_validation_artifact = DATA_VALIDATION_ARTIFACT(
                    validation_status=validation_status,
                    message=validation_error_msg,
                    drift_report_file_path=self.data_validation_config.drift_report_file_path,
                )

    
                logging.info(f"Data validation artifact: {data_validation_artifact}")
                return data_validation_artifact
            except Exception as e:
                raise CustomException(e, sys)


if __name__ =='__main__':
    ingestion_config=DATA_INGESTION_CONFIG()
    ingestion_artifact=DATA_INGESTION_ARTIFACT(
        ingestion_config.train_data_file_path,
        ingestion_config.test_data_file_path
    )

    validation=DataValidation(
        data_ingestion_artifact=ingestion_artifact,
        data_validation_config=DATA_VALIDATION_CONFIG()
    )
    validation.initiate_data_validation()
