import yaml
import os
import dill 
import sys
import numpy as np
import pandas as pd
from src.exception import CustomException

# read yaml file
def read_yaml_file(file_path:str)-> dict:
    with open(file_path) as yaml_file:
        return yaml.safe_load(yaml_file)


# write yeaml file
def write_yaml_file(file_path:str,content:object,replace:bool=False)->None:
    if replace:
        if os.path.exists(file_path):
            os.remove(file_path)
    os.makedirs(os.path.dirname(file_path),exist_ok=True)
    with open(file_path,'w') as file:
        yaml.dump(content,file)


#read csv data
def read_csv_data(file_path:str)->pd.DataFrame:
    try:
        return(pd.read_csv(file_path))
    except Exception as e:
        raise CustomException(e,sys)


# save object
def save_obj(obj_file_path:str,obj:object)->None:
    try:
        os.makedirs(os.path.dirname(obj_file_path),exist_ok=True)
        with open(obj_file_path,'wb') as file:
            dill.dump(obj,file)
    except Exception as e:
        raise CustomException (e,sys)


# save numpy files
def save_numpy_array_file(file_path:str,nparray:np.array):
    try:
        os.makedirs(os.path.dirname(file_path),exist_ok=True)
        with open(file_path,'wb') as file:
            np.save(file,nparray)
    except Exception as e:
        raise CustomException (e,sys)


# obj to date and drop columns
def date_change(X,drop_cols):
    X=X.copy()
    X['date']=pd.to_datetime(X['date'])
    d=pd.to_datetime(X['date'])
    X['day']=d.dt.day
    X['month']=d.dt.month
    X['dayofweek']=d.dt.day_of_week
    return X.drop([drop_cols],axis=1,errors='ignore')