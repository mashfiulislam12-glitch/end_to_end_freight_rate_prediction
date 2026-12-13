import os
from dataclasses import dataclass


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
    data_transformer_obj_file_path:str=os.path.join(data_transformation_dir,'transformer.pkl')

    