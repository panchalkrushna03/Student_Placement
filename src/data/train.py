import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import mlflow

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

import yaml
def load_data(path):
    """Load dataset"""
    df = pd.read_csv(path)
    print("Data Loaded:", df.shape)
    return df


def preprocess_data(df):
    """Full preprocessing"""

    # Remove duplicates
    df = df.drop_duplicates()

    # Handle missing values
    if "salary_package_lpa" in df.columns:
        df["salary_package_lpa"] = df["salary_package_lpa"].fillna(0)

    # Encode categorical variables
    df = pd.get_dummies(df, columns=["branch", "college_tier"], drop_first=True)

    print("Preprocessing Done")
    return df


def split_data(df):
    """Split dataset"""
    X = df.drop("placement_status", axis=1)
    y = df["placement_status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Train Shape:", X_train.shape)
    print("Test Shape:", X_test.shape)

    return X_train, X_test, y_train, y_test


def save_split_data(X_train, X_test, y_train, y_test):
    """Save split data"""

    processed_path = Path(r"D:\Final_ML_Projects\studentperformance\data\processed")
    processed_path.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(processed_path / "X_train.csv", index=False)
    X_test.to_csv(processed_path / "X_test.csv", index=False)
    y_train.to_csv(processed_path / "y_train.csv", index=False)
    y_test.to_csv(processed_path / "y_test.csv", index=False)

    print("Train-test data saved in data/processed/")


def scale_data(X_train, X_test):
    """Feature scaling"""

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, scaler


def train_model(X_train, y_train):
    """Train model"""

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ) 

    model.fit(X_train, y_train)

    print("Model Training Completed")
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate model"""

    y_pred = model.predict(X_test)

    print("\nEvaluation Results")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))


def save_model(model, scaler):
    """Save model and scaler"""

    Path("models").mkdir(exist_ok=True)

    with open(r"D:\Final_ML_Projects\studentperformance\models\model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open(r"D:\Final_ML_Projects\studentperformance\models\scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    print("Model & Scaler Saved")


def main():

    # 1 Load data
    df = load_data(r"D:\Final_ML_Projects\studentperformance\data\external\student_placement_synthetic.csv")

    # 2 Preprocess
    df = preprocess_data(df)

    # 3 Split
    X_train, X_test, y_train, y_test = split_data(df)

    # 4 Save split data ✅
    save_split_data(X_train, X_test, y_train, y_test)

    # 5 Scale
    X_train, X_test, scaler = scale_data(X_train, X_test)

    # 6 Train
    model = train_model(X_train, y_train)

    # 7 Evaluate
    evaluate_model(model, X_test, y_test)



    # Load params
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    max_iter = params["model"]["max_iter"]
    test_size = params["train"]["test_size"]


    # MLflow tracking

    with mlflow.start_run():

        model = train_model(X_train, y_train)

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)

        #  Log parameters
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("model_type", "RandomForest")

        #  Log metrics
        mlflow.log_metric("accuracy", acc)

        #  Log model
        mlflow.sklearn.log_model(model, "model")

    # 8 Save model
    save_model(model, scaler)


if __name__ == "__main__":
    main()