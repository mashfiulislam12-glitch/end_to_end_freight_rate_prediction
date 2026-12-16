import os
import sys
from dotenv import load_dotenv
from src.constants import *
from src.exception import CustomException
from src.logger import logging
from src.utils.main_utils import *
from huggingface_hub import HfApi, hf_hub_download

load_dotenv()

def get_model(repo_id: str = HF_REPO_ID, filename: str = HF_MODEL_FILENAME):
    try:
        hf_token = os.getenv("HF_TOKEN")
        api = HfApi(token=hf_token)
        model_exists=api.file_exists(
            repo_id=repo_id,
            filename=filename,
            repo_type='model',
            token=hf_token
        )

        if not model_exists:
            logging.info('model does not exists')
            return None

        download_model_path=hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type='model',
            token=hf_token
            )

        return load_obj(download_model_path)
    except Exception as e:
        raise CustomException(e,sys)
