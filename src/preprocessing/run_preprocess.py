import sys
import os

# Add project root to PYTHONPATH
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
print("PROJECT ROOT:", ROOT)
sys.path.insert(0, ROOT)

import pandas as pd
from src.preprocessing.preprocess import preprocess_and_save

df = pd.read_csv("data/raw/Engineered_data.csv")
preprocess_and_save(df, target_col="Outcome")
