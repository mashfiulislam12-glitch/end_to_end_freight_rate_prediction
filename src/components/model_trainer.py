import os
import sys
from src.exception import CustomException
from src.logger import logging
from src.entity.artifact_entity import *
from src.entity.config_entity import *
from src.constants import *
from catboost import CatBoostRegressor

class ModelTrainer:
    def __init__(self,data_ingestion_artifact:DATA_INGESTION_ARTIFACT,
                 data_transformation_artifact:DATA_TRANSFORMATION_ARTIFACT,
                 model_training_config:MODEL_TRAINING_CONFIG):
        self.data_ingestion_artifact=data_ingestion_artifact
        self.data_transformation_artifact=data_transformation_artifact
        self.model_training_config=model_training_config

    def get_model(self):
        try:
            model=CatBoostRegressor(iterations=300,depth=6,learning_rate=0.05)
            return model
        except Exception as e:
            raise CustomException(e,sys)

    def initiate_model_training()