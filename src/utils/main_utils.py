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

# read numpy file
def read_numpy_file(file_path:str):
    try:
        with open(file_path,'rb') as file:
            return np.load(file)
    except Exception as e:
        raise CustomException(e,sys)

    
def load_obj(file_path:str):
    try:
        with open(file_path,'rb') as file:
            obj=dill.load(file)
        return obj
    except Exception as e:
        raise CustomException(e,sys)