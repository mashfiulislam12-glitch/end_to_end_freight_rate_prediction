import sys
import numpy as np
from src.entity.config_entity import *
from src.entity.artifact_entity import *
from src.exception import CustomException
from src.logger import logging
from src.utils.main_utils import *
from src.constants import *
from src.components.data_validation import DataValidation
from sklearn.preprocessing import OneHotEncoder,OrdinalEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer 
from sklearn.pipeline import Pipeline




class DataTransformation:
    def __init__(self,data_validation_artifact:DATA_VALIDATION_ARTIFACT,
                 data_ingestion_artifact:DATA_INGESTION_ARTIFACT,
                 data_transformation_config:DATA_TRANSFORMATION_CONFIG):
        self.data_transformation_config=data_transformation_config
        self.data_ingestion_artifact=data_ingestion_artifact
        self.data_validation_artifact=data_validation_artifact

    def get_transformer_obj(self):
        try:
            schema=read_yaml_file(SCHEMA_PATH)
            num_columns=schema['num_features']
            or_columns=schema['or_columns']
            oh_columns=schema['oh_columns']
            ord_categories=[schema['ord_categories']]

            num_pipe=Pipeline(
                steps=[
                    ('imputer',SimpleImputer(strategy='median')),
                    ('scaler',StandardScaler())
                ]
            )

            ord_pipe=Pipeline(
                steps=[
                    ('imputer',SimpleImputer(strategy='most_frequent')),
                    ('encode',OrdinalEncoder(categories=ord_categories,
                                            handle_unknown='use_encoded_value',
                                            unknown_value=-1))
                ]
            )

            ohe_pipe=Pipeline(
                steps=[
                    ('imputer',SimpleImputer(strategy='most_frequent')),
                    ('ohe',OneHotEncoder(handle_unknown='ignore',sparse_output=False))
                ]
            )
        
            preprocessor=ColumnTransformer(
                transformers=[
                    ('num_trans',num_pipe,num_columns),
                    ('ore_trans',ord_pipe,or_columns),
                    ('ohe_trans',ohe_pipe,oh_columns)
                ]
            )

            logging.info('preprocessor object created')

            return preprocessor
        except Exception as e:
            raise CustomException(e,sys)
    def initiate_data_transformation(self)->DATA_TRANSFORMATION_ARTIFACT:
        try:
            
            if not self.data_validation_artifact.validation_status:
                raise CustomException(self.data_validation_artifact.message)
            train_data=read_csv_data(self.data_ingestion_artifact.
                                    train_file_path)
            test_data=read_csv_data(self.data_ingestion_artifact.
                                    test_file_path)
            X_train=train_data.drop(columns=TARGET_COLUMN)
            y_train=train_data[TARGET_COLUMN]
            y_train_arr=np.array(y_train)

            X_test=test_data.drop(columns=TARGET_COLUMN)
            y_test=test_data[TARGET_COLUMN]
            y_test_arr=np.array(y_test)


            preprocessor=self.get_transformer_obj()
            X_train_arr=preprocessor.fit_transform(X_train)
            X_test_arr=preprocessor.transform(X_test)

            train_array=np.c_[X_train_arr,y_train_arr]
            test_array=np.c_[X_test_arr,y_test_arr]

            trans_train_file_path=self.data_transformation_config.trans_train_data_file_path
            save_numpy_array_file(trans_train_file_path,train_array)

            trans_test_file_path=self.data_transformation_config.trans_test_data_file_path
            save_numpy_array_file(trans_test_file_path,test_array)

            obj_file_path=self.data_transformation_config.data_transformer_obj_file_path

            save_obj(obj_file_path=obj_file_path,obj=preprocessor)

            data_transformation_artifact=DATA_TRANSFORMATION_ARTIFACT(
            transformed_obj_file_path=obj_file_path,
            trans_train_data_file_path=trans_train_file_path,
            trans_test_data_file_path=trans_test_file_path
            )

            logging.info('transformer object saved')
            return data_transformation_artifact

        except Exception as e:
            raise CustomException(e,sys)
        
if __name__=='__main__':
    ingestion_config = DATA_INGESTION_CONFIG()
    ingestion_artifact = DATA_INGESTION_ARTIFACT(
        train_file_path=ingestion_config.train_data_file_path,
        test_file_path=ingestion_config.test_data_file_path,
    )
    validation = DataValidation(
        data_validation_config=DATA_VALIDATION_CONFIG(),
        data_ingestion_artifact=ingestion_artifact,
    )
    validation_artifact = validation.initiate_data_validation()

    transform=DataTransformation(
        data_validation_artifact=validation_artifact,
        data_ingestion_artifact=ingestion_artifact,
        data_transformation_config=DATA_TRANSFORMATION_CONFIG()
    )

    transform.initiate_data_transformation() 
