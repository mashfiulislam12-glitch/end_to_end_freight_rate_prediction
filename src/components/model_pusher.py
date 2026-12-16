import json
import os
import sys

from huggingface_hub import HfApi
from sklearn.pipeline import Pipeline
from dotenv import load_dotenv

from src.entity.artifact_entity import MODEL_EVALUATION_ARTIFACT
from src.entity.config_entity import (
    DATA_TRANSFORMATION_CONFIG,
    MODEL_EVALUATION_CONFIG,
    MODEL_PUSHER_CONFIG,
)
from src.exception import CustomException
from src.logger import logging
from src.utils.main_utils import load_obj, save_obj

load_dotenv()


class ModelPusher:
    def __init__(
        self,
        model_evaluation_artifact: MODEL_EVALUATION_ARTIFACT,
        model_pusher_config: MODEL_PUSHER_CONFIG,
    ):
        self.model_evaluation_artifact = model_evaluation_artifact
        self.model_pusher_config = model_pusher_config
        self.hf_token = os.getenv("HF_TOKEN")

    def initiate_model_pusher(self) -> str:
        try:
            if not self.model_evaluation_artifact.is_model_accepted:
                result = {
                    "status": "skipped",
                    "reason": "The evaluated model was not accepted.",
                    "repo_id": self.model_pusher_config.hf_repo_id,
                }
                self._write_result(result)
                logging.info(result["reason"])
                return self.model_pusher_config.push_result_path

            if not self.hf_token:
                raise ValueError("HF_TOKEN is not set")

            model = load_obj(self.model_evaluation_artifact.trained_model_path)
            transformer = load_obj(
                DATA_TRANSFORMATION_CONFIG().data_transformer_obj_file_path
            )
            inference_model = Pipeline(
                steps=[("preprocessor", transformer), ("model", model)]
            )

            bundle_path = self.model_pusher_config.model_bundle_file_path
            save_obj(obj_file_path=bundle_path, obj=inference_model)

            api = HfApi(token=self.hf_token)
            api.create_repo(
                repo_id=self.model_pusher_config.hf_repo_id,
                repo_type="model",
                exist_ok=True,
            )
            commit = api.upload_file(
                path_or_fileobj=bundle_path,
                path_in_repo=self.model_pusher_config.hf_model_file_name,
                repo_id=self.model_pusher_config.hf_repo_id,
                repo_type="model",
                commit_message="Publish accepted freight rate model",
            )

            result = {
                "status": "uploaded",
                "repo_id": self.model_pusher_config.hf_repo_id,
                "filename": self.model_pusher_config.hf_model_file_name,
                "commit_url": getattr(commit, "commit_url", None),
                "commit_oid": getattr(commit, "oid", None),
            }
            self._write_result(result)
            logging.info(
                "Model uploaded to https://huggingface.co/%s",
                self.model_pusher_config.hf_repo_id,
            )
            return self.model_pusher_config.push_result_path
        except Exception as e:
            raise CustomException(e, sys) from e

    def _write_result(self, result: dict) -> None:
        result_path = self.model_pusher_config.push_result_path
        os.makedirs(os.path.dirname(result_path), exist_ok=True)
        with open(result_path, "w", encoding="utf-8") as result_file:
            json.dump(result, result_file, indent=2)


if __name__ == "__main__":
    evaluation_config = MODEL_EVALUATION_CONFIG()
    with open(evaluation_config.evaluation_result_path, encoding="utf-8") as result_file:
        evaluation_result = json.load(result_file)

    evaluation_artifact = MODEL_EVALUATION_ARTIFACT(
        is_model_accepted=evaluation_result["is_model_accepted"],
        hf_repo_id=evaluation_result["hf_repo_id"],
        trained_model_path=evaluation_result["trained_model_path"],
    )
    pusher = ModelPusher(
        model_evaluation_artifact=evaluation_artifact,
        model_pusher_config=MODEL_PUSHER_CONFIG(),
    )
    pusher.initiate_model_pusher()
