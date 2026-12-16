import sys

from src.components.data_ingestion import DataIngestion
from src.components.data_validation import DataValidation
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.entity.config_entity import (
    DATA_INGESTION_CONFIG,
    DATA_VALIDATION_CONFIG,
    DATA_TRANSFORMATION_CONFIG,
    MODEL_TRAINING_CONFIG,
)
from src.exception import CustomException
from src.logger import logging


class TrainingPipeline:
    """Run the data preparation and model training stages in order."""

    def run_pipeline(self):
        try:
            logging.info("Starting training pipeline")

            ingestion = DataIngestion(DATA_INGESTION_CONFIG())
            ingestion_artifact = ingestion.initiate_data_ingestion()

            validation = DataValidation(
                data_validation_config=DATA_VALIDATION_CONFIG(),
                data_ingestion_artifact=ingestion_artifact,
            )
            validation_artifact = validation.initiate_data_validation()
            if not validation_artifact.validation_status:
                raise CustomException(
                    f"Data validation failed: {validation_artifact.message}", sys
                )

            transformation = DataTransformation(
                data_validation_artifact=validation_artifact,
                data_ingestion_artifact=ingestion_artifact,
                data_transformation_config=DATA_TRANSFORMATION_CONFIG(),
            )
            transformation_artifact = transformation.initiate_data_transformation()

            trainer = ModelTrainer(
                data_transformation_artifact=transformation_artifact,
                model_training_config=MODEL_TRAINING_CONFIG(),
            )
            training_artifact = trainer.initiate_model_training()

            logging.info("Training pipeline completed")
            return training_artifact
        except Exception as e:
            raise CustomException(e, sys) from e


if __name__ == "__main__":
    TrainingPipeline().run_pipeline()
