from dataclasses import dataclass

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