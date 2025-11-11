import sys
import os

# Add project root
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.insert(0, ROOT)

import mlflow
import optuna
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data.load_data import load_processed_data, get_column_types
from src.preprocessing.preprocess import build_preprocessing_pipeline


TARGET = "Outcome"


def objective(trial):

    print(f"\n=== Running Trial {trial.number} ===")

    # Suggested hyperparameters
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 400),
        "max_depth": trial.suggest_int("max_depth", 2, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0)
    }

    # Load training data
    train_df = pd.read_csv("data/processed/train.csv")
    num_cols, cat_cols = get_column_types(train_df, TARGET)

    X_train, y_train, X_test, y_test = load_processed_data(
        train_file="train.csv",
        test_file="test.csv",
        target_col=TARGET
    )

    preprocessor = build_preprocessing_pipeline(num_cols, cat_cols)

    model = XGBClassifier(**params)

    pipe = Pipeline([
        ("preprocess", preprocessor),
        ("clf", model)
    ])

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("mlops_healthcare_optuna")

    # MLflow run per trial
    with mlflow.start_run():
        mlflow.log_params(params)

        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        acc = accuracy_score(y_test, preds)
        mlflow.log_metric("accuracy", acc)

        print(f"Trial {trial.number} Accuracy = {acc:.4f}")

        return acc


def run_optuna_study():
    print("\n===============")
    print("Running Optuna")
    print("===============")

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=10, show_progress_bar=True)

    print("\nBest Accuracy:", study.best_value)
    print("Best Parameters:", study.best_params)


if __name__ == "__main__":
    run_optuna_study()
