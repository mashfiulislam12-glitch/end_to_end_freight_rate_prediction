import json
import os
import sys

import pandas as pd
from sklearn.metrics import r2_score, root_mean_squared_error

from src.configuration.hf_connection import get_model
from src.constants import TARGET_COLUMN
from src.entity.artifact_entity import (
    DATA_INGESTION_ARTIFACT,
    DATA_TRANSFORMATION_ARTIFACT,
    MODEL_EVALUATION_ARTIFACT,
    MODEL_TRAINING_ARTIFACT,
)
from src.entity.config_entity import (
    DATA_INGESTION_CONFIG,
    DATA_TRANSFORMATION_CONFIG,
    MODEL_EVALUATION_CONFIG,
    MODEL_TRAINING_CONFIG,
)
from src.exception import CustomException
from src.logger import logging
from src.utils.main_utils import load_obj


class ModelEvaluation:
    def __init__(
        self,
        model_evaluation_config: MODEL_EVALUATION_CONFIG,
        data_ingestion_artifact: DATA_INGESTION_ARTIFACT,
        data_transformation_artifact: DATA_TRANSFORMATION_ARTIFACT,
        model_training_artifact: MODEL_TRAINING_ARTIFACT,
    ):
        self.model_evaluation_config = model_evaluation_config
        self.data_ingestion_artifact = data_ingestion_artifact
        self.data_transformation_artifact = data_transformation_artifact
        self.model_training_artifact = model_training_artifact

    def initiate_model_evaluation(self) -> MODEL_EVALUATION_ARTIFACT:
        try:
            test_df = pd.read_csv(self.data_ingestion_artifact.test_file_path)
            X_test = test_df.drop(columns=[TARGET_COLUMN])
            y_test = test_df[TARGET_COLUMN]

            transformer = load_obj(
                self.data_transformation_artifact.transformed_obj_file_path
            )
            new_model = load_obj(
                self.model_training_artifact.model_trainer_obj_file_path
            )
            X_test_transformed = transformer.transform(X_test)
            new_predictions = new_model.predict(X_test_transformed)
            new_r2 = float(r2_score(y_test, new_predictions))
            new_rmse = float(root_mean_squared_error(y_test, new_predictions))

            # The deployed incumbent is a full pipeline, so score both models
            # from the same raw test rows.
            existing_model = get_model(
                repo_id=self.model_evaluation_config.hf_repo_id,
                filename=self.model_evaluation_config.hf_model_file_name,
            )
            existing_r2 = None
            existing_rmse = None
            if existing_model is None:
                is_accepted = True
            else:
                existing_predictions = existing_model.predict(X_test)
                existing_r2 = float(r2_score(y_test, existing_predictions))
                existing_rmse = float(
                    root_mean_squared_error(y_test, existing_predictions)
                )
                is_accepted = new_r2 > existing_r2

            result = {
                "is_model_accepted": is_accepted,
                "hf_repo_id": self.model_evaluation_config.hf_repo_id,
                "trained_model_path": self.model_training_artifact.model_trainer_obj_file_path,
                "new_model_r2": new_r2,
                "new_model_rmse": new_rmse,
                "existing_model_r2": existing_r2,
                "existing_model_rmse": existing_rmse,
            }
            result_path = self.model_evaluation_config.evaluation_result_path
            os.makedirs(os.path.dirname(result_path), exist_ok=True)
            with open(result_path, "w", encoding="utf-8") as result_file:
                json.dump(result, result_file, indent=2)

            logging.info("Model evaluation result saved to %s", result_path)
            return MODEL_EVALUATION_ARTIFACT(
                is_model_accepted=is_accepted,
                hf_repo_id=self.model_evaluation_config.hf_repo_id,
                trained_model_path=self.model_training_artifact.model_trainer_obj_file_path,
            )
        except Exception as e:
            raise CustomException(e, sys) from e


if __name__ == "__main__":
    ingestion_config = DATA_INGESTION_CONFIG()
    ingestion_artifact = DATA_INGESTION_ARTIFACT(
        train_file_path=ingestion_config.train_data_file_path,
        test_file_path=ingestion_config.test_data_file_path,
    )

    transformation_config = DATA_TRANSFORMATION_CONFIG()
    transformation_artifact = DATA_TRANSFORMATION_ARTIFACT(
        transformed_obj_file_path=transformation_config.data_transformer_obj_file_path,
        trans_train_data_file_path=transformation_config.trans_train_data_file_path,
        trans_test_data_file_path=transformation_config.trans_test_data_file_path,
    )

    training_config = MODEL_TRAINING_CONFIG()
    training_artifact = MODEL_TRAINING_ARTIFACT(
        model_trainer_obj_file_path=training_config.model_trainer_obj_file_path,
        model_metrics_file_path=training_config.model_metrics_file_path,
    )

    evaluator = ModelEvaluation(
        model_evaluation_config=MODEL_EVALUATION_CONFIG(),
        data_ingestion_artifact=ingestion_artifact,
        data_transformation_artifact=transformation_artifact,
        model_training_artifact=training_artifact,
    )
    evaluator.initiate_model_evaluation()
