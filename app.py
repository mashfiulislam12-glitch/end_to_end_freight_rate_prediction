import pandas as pd

from src.utils.main_utils import read_yaml_file
from src.constants import SCHEMA_PATH
schema=read_yaml_file(SCHEMA_PATH)
all_columns=schema['only_columns']
drop_columns=schema['drop_columns']