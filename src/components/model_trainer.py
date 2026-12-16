import os
import sys
import json
import pandas as pd
import numpy as np
from src.exception import CustomException
from src.logger import logging
from src.entity.artifact_entity import *
from src.entity.config_entity import *
from src.constants import *
from src.utils.main_utils import *
from catboost import CatBoostRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV,TimeSeriesSplit
from sklearn.metrics import root_mean_squared_error,r2_score
import mlflow
import mlflow.sklearn
import mlflow.catboost

class ModelTrainer:
    def __init__(self,data_transformation_artifact:DATA_TRANSFORMATION_ARTIFACT,
                 model_training_config:MODEL_TRAINING_CONFIG):
        self.data_transformation_artifact=data_transformation_artifact
        self.model_training_config=model_training_config

    def get_model(self,X_train:pd.DataFrame,y_train:pd.DataFrame):
        try:
            cv=TimeSeriesSplit(n_splits=5)
            models={
                'linear_regression':(
                LinearRegression(),
                {
                    "fit_intercept": [True, False],
                        "positive": [False, True],
                },
                ),
                'catboost':(
                    CatBoostRegressor(
                        loss_function="RMSE",
                        verbose=False,
                        random_seed=42,
                        thread_count=-1,
                    ),
                    {
                        "iterations": [300, 600],
                        "depth": [6, 8],
                        "learning_rate": [0.03, 0.1],
                        "l2_leaf_reg": [3, 5],
                    }
                )
            }

            best_model_name=None
            best_model=None
            best_rmse=float('inf')
            for name,(model,paramd_grid) in models.items():
                with mlflow.start_run(run_name=name,nested=True):
                    search=GridSearchCV(
                        estimator=model,
                        param_grid=paramd_grid,
                        scoring='neg_root_mean_squared_error',
                        cv=cv,
                        n_jobs=-1,
                        refit=True,
                        verbose=1,
                        error_score="raise",
                    )
                    search.fit(X_train,y_train)

                    model=search.best_estimator_

                    if name=='catboost':
                        mlflow.catboost.log_model(model,name=name)
                    else:
                        mlflow.sklearn.log_model(model,name=name)

                    cv_rmse=-search.best_score_

                    params=search.best_params_
                    pred=model.predict(X_train)
                    r2_sc=r2_score(y_train,pred)

                    mlflow.log_params(params)
                    mlflow.log_metric('rmse',cv_rmse)
                    mlflow.log_metric('r2',r2_sc)

                    if cv_rmse<best_rmse:
                        best_model_name=name
                        best_model=search.best_estimator_
                        best_rmse=cv_rmse
                        best_params=params

            return best_model_name,best_model,best_rmse,best_params
        except Exception as e:
            raise CustomException(e,sys)
    def initiate_model_training(self):
        try:
            mlflow.set_tracking_uri('http://127.0.0.1:5001')
            mlflow.set_experiment('Freight_rate_prediction')
            with mlflow.start_run():
                train_arr = np.load(
                    self.data_transformation_artifact.trans_train_data_file_path
                )
                test_arr = np.load(
                    self.data_transformation_artifact.trans_test_data_file_path
                )

                X_train,y_train=train_arr[:,:-1],train_arr[:,-1]
                X_test,y_test=test_arr[:,:-1],test_arr[:,-1]

            
                best_model_name,best_model,best_rmse,params=self.get_model(X_train,y_train)

                if best_model_name=='catboost':
                    mlflow.catboost.log_model(best_model,name=best_model_name)
                else:
                    mlflow.sklearn.log_model(best_model,name=best_model_name)

                mlflow.set_tag('best model name',best_model_name)
                predictions = best_model.predict(X_test)
                test_rmse = root_mean_squared_error(y_test, predictions)
                test_r2 = r2_score(y_test, predictions)

                mlflow.log_params(params)
                mlflow.log_metric('train_rmse',best_rmse)
                mlflow.log_metric('test_rmse',test_rmse)
                mlflow.log_metric('test_r2',test_r2)

                obj_file_path=self.model_training_config.model_trainer_obj_file_path
                save_obj(obj_file_path=obj_file_path,obj=best_model)

                mlflow.log_artifact(obj_file_path)

                metrics = {
                    "best_model_name": best_model_name,
                    "best_train_rmse": float(best_rmse),
                    "best_model_params":params,
                    "test_rmse": float(test_rmse),
                    "test_r2": float(test_r2),
                }
                metrics_file_path=self.model_training_config.model_metrics_file_path
                os.makedirs(os.path.dirname(metrics_file_path),exist_ok=True)
                with open(metrics_file_path, "w") as f:
                    json.dump(metrics, f, indent=4)

                mlflow.log_artifact(metrics_file_path)
                return MODEL_TRAINING_ARTIFACT(
                    obj_file_path,
                    metrics_file_path
                )
        except Exception as e:
            raise CustomException(e,sys)

if __name__=='__main__':
    trans_config=DATA_TRANSFORMATION_CONFIG()
    trans_artifact=DATA_TRANSFORMATION_ARTIFACT(
        transformed_obj_file_path=trans_config.data_transformer_obj_file_path,
        trans_train_data_file_path=trans_config.trans_train_data_file_path,
        trans_test_data_file_path=trans_config.trans_test_data_file_path
    )
    model_trainer=ModelTrainer(
        data_transformation_artifact=trans_artifact,
        model_training_config=MODEL_TRAINING_CONFIG(),
    )

    model_trainer.initiate_model_training()

    
