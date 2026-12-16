import os
from dataclasses import dataclass
from src.constants import *


ARTIFACT_DIR='artifact'

@dataclass
class DATA_INGESTION_CONFIG:
    data_ingetion_dir:str=os.path.join(ARTIFACT_DIR,'data_ingestion')
    feature_store_dir:str=os.path.join(data_ingetion_dir,'feature_store')
    ingested_dir:str=os.path.join(data_ingetion_dir,'ingested')
    raw_data_file_path:str=os.path.join(feature_store_dir,'data.csv')
    train_data_file_path:str=os.path.join(ingested_dir,'train_data.csv')
    test_data_file_path:str=os.path.join(ingested_dir,'test_data.csv')

@dataclass
class DATA_VALIDATION_CONFIG:
    data_validatoin_dir:str=os.path.join(ARTIFACT_DIR,'data_validation')
    
    drift_report_file_path:str=os.path.join(data_validatoin_dir,'drift_report.yaml')


@dataclass
class DATA_TRANSFORMATION_CONFIG:
    data_transformation_dir:str=os.path.join(ARTIFACT_DIR,'data_transformation')
    data_transformer_obj_dir:str=os.path.join(data_transformation_dir,'transformer')
    data_transformer_obj_file_path:str=os.path.join(data_transformer_obj_dir,'transformer.pkl')
    transformed_data_dir:str=os.path.join(data_transformation_dir,'transformed_data')
    trans_train_data_file_path=os.path.join(transformed_data_dir,'trans_train.npy')
    trans_test_data_file_path=os.path.join(transformed_data_dir,'trans_test.npy')

@dataclass
class MODEL_TRAINING_CONFIG:
    model_training_dir:str=os.path.join(ARTIFACT_DIR,'model_train')
    model_trainer_obj_file_path=os.path.join(model_training_dir,'model_trainer.pkl')
    model_metrics_file_path=os.path.join(model_training_dir,'model_metrics.json')

@dataclass
class MODEL_EVALUATION_CONFIG:
    hf_repo_id:str=HF_REPO_ID
    hf_model_file_name:str=HF_MODEL_FILENAME
    evaluation_result_path:str=os.path.join(ARTIFACT_DIR,'model_evaluation','model_evaluation.json')

@dataclass
class MODEL_PUSHER_CONFIG:
    hf_repo_id:str=HF_REPO_ID
    hf_model_file_name:str=HF_MODEL_FILENAME
    model_bundle_file_path:str=os.path.join(ARTIFACT_DIR,'model_pusher','model.pkl')
    push_result_path:str=os.path.join(ARTIFACT_DIR,'model_pusher','push_result.json')
