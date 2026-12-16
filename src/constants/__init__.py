import os

TARGET_COLUMN='posted_rate'
SQL_QUERY='SELECT * FROM train_test'

PREPROCESSING_OBJ_FILE_PATH='preprocessor.pkl'
MODEL_OBJ_PATH='model.pkl'

SCHEMA_PATH=os.path.join('config','schema.yaml')


HF_REPO_ID: str = "mahi50502/Freight_rate_prediction"
HF_MODEL_FILENAME: str = "model.pkl"