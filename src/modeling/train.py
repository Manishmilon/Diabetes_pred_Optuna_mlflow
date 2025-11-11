import sys
import os

# Add project root
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.insert(0, ROOT)

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data.load_data import load_processed_data
from src.data.load_data import get_column_types   # ✅ new
from src.preprocessing.preprocess import build_preprocessing_pipeline


def train():

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("mlops_healthcare_training")

    TARGET = "Outcome"

    # ✅ Load train.csv to automatically detect feature types
    train_df = pd.read_csv("data/processed/train.csv")
    num_cols, cat_cols = get_column_types(train_df, TARGET)

    print("Numeric Columns:", num_cols)
    print("Categorical Columns:", cat_cols)

    # ✅ Load train/test
    X_train, y_train, X_test, y_test = load_processed_data(
        train_file="train.csv",
        test_file="test.csv",
        target_col=TARGET
    )

    # ✅ Dynamic preprocessing pipeline
    preprocessor = build_preprocessing_pipeline(num_cols, cat_cols)

    # ✅ Choose your model hyperparameters
    params = {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.1
    }

    model = XGBClassifier(**params)

    pipe = Pipeline([
        ("preprocess", preprocessor),
        ("clf", model)
    ])

    # ✅ MLflow Run — logs model + metrics to mlruns/
    with mlflow.start_run():

        mlflow.log_params(params)
        mlflow.log_param("num_cols", num_cols)
        mlflow.log_param("cat_cols", cat_cols)

        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        mlflow.sklearn.log_model(pipe, "model")

        print("Training complete. Acc:", acc, "F1:", f1)


if __name__ == "__main__":
    train()
