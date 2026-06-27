"""Machine learning model utilities for RAN-OPS quality classification.

Implemented computational intelligence models:
1. Random Forest Classifier
2. Neural Network / Multi-Layer Perceptron Classifier
3. Support Vector Machine Classifier
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURE_COLUMNS = [
    "Operator", "Network_Mode", "Band", "RSRP", "RSRQ", "SINR",
    "DL_Throughput", "UL_Throughput", "Latency", "Jitter"
]
TARGET_COLUMN = "Quality_Class"

MODEL_OPTIONS = {
    "random_forest": "Random Forest Classifier",
    "neural_network": "Neural Network / MLP Classifier",
    "svm": "Support Vector Machine / SVM Classifier",
}


@dataclass
class ModelResult:
    pipeline: Pipeline
    accuracy: float
    report: str
    confusion: Any
    labels: list[str]
    model_type: str
    model_name: str


def build_preprocessor() -> ColumnTransformer:
    numeric_features = ["RSRP", "RSRQ", "SINR", "DL_Throughput", "UL_Throughput", "Latency", "Jitter"]
    categorical_features = ["Operator", "Network_Mode", "Band"]

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )


def build_model(model_type: str = "random_forest"):
    """Create the selected classifier."""
    if model_type == "neural_network":
        return MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.0005,
            learning_rate="adaptive",
            max_iter=1500,
            early_stopping=False,
            random_state=42,
        )

    if model_type == "svm":
        return SVC(
            kernel="rbf",
            C=2.0,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42,
        )

    # Default and most interpretable baseline model.
    return RandomForestClassifier(
        n_estimators=250,
        random_state=42,
        class_weight="balanced",
        min_samples_leaf=2,
    )


def build_pipeline(model_type: str = "random_forest") -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", build_model(model_type)),
        ]
    )


def train_quality_model(df: pd.DataFrame, model_type: str = "random_forest") -> ModelResult:
    """Train one selected AI/CI model to classify RF quality."""
    if model_type not in MODEL_OPTIONS:
        raise ValueError(f"Unknown model_type={model_type}. Choose from {list(MODEL_OPTIONS)}")

    df = df.copy()
    df = df[df[TARGET_COLUMN] != "Unknown"]
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])

    if len(df) < 20:
        raise ValueError("At least 20 valid rows are needed to train the model.")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # Stratification may fail if a class has only one sample.
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=stratify
    )

    pipeline = build_pipeline(model_type=model_type)
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    labels = sorted(y.unique().tolist())
    accuracy = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, labels=labels, zero_division=0)
    cm = confusion_matrix(y_test, preds, labels=labels)

    return ModelResult(
        pipeline=pipeline,
        accuracy=accuracy,
        report=report,
        confusion=cm,
        labels=labels,
        model_type=model_type,
        model_name=MODEL_OPTIONS[model_type],
    )


def train_all_models(df: pd.DataFrame) -> dict[str, ModelResult]:
    """Train all implemented AI models and return their results."""
    return {
        model_type: train_quality_model(df, model_type=model_type)
        for model_type in MODEL_OPTIONS
    }


def save_model(pipeline: Pipeline, output_path: str) -> None:
    joblib.dump(pipeline, output_path)


def load_model(model_path: str) -> Pipeline:
    return joblib.load(model_path)
