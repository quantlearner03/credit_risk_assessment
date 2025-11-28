import pandas as pd
import numpy as np

def load_csv(file_path):
    df = pd.read_csv(file_path)
    return df