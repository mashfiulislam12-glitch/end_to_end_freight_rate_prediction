from dataclasses import dataclass
from src.constants import *

@dataclass
class DATA_INGESTION_ARTIFACT:
    train_file_path:str
    test_file_path:str

@dataclass
class DATA_VALIDATION_ARTIFACT:
    validation_status:bool
    message:str
    drift_report_file_path:str

@dataclass
class DATA_TRANSFORMATION_ARTIFACT:
    transformed_obj_file_path:str
    trans_train_data_file_path:str
    trans_test_data_file_path:str

@dataclass
class MODEL_TRAINING_ARTIFACT:
    model_trainer_obj_file_path:str
    model_metrics_file_path:str

@dataclass
class MODEL_EVALUATION_ARTIFACT:
    is_model_accepted:bool
    hf_repo_id:str
    trained_model_path:str