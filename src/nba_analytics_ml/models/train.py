from __future__ import annotations

from dataclasses import dataclass

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class TrainResult:
    model: object
    metrics: dict[str, float]


def train_win_model(
    df: pd.DataFrame,
    *,
    feature_cols: list[str],
    target_col: str = "win",
    test_size: float = 0.2,
    random_state: int = 42,
    calibrate: bool = True,
) -> TrainResult:
    X = df[feature_cols].astype(float)
    y = df[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(steps=[("scale", StandardScaler())]),
                feature_cols,
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    base = Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("clf", LogisticRegression(max_iter=2000, n_jobs=None)),
        ]
    )

    if calibrate:
        model = CalibratedClassifierCV(base, method="isotonic", cv=3)
    else:
        model = base

    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "auc": float(roc_auc_score(y_test, proba)),
        "log_loss": float(log_loss(y_test, proba)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "positive_rate": float(np.mean(y_test)),
    }

    return TrainResult(model=model, metrics=metrics)


def mlflow_log_run(
    *,
    experiment_name: str,
    model: object,
    metrics: dict[str, float],
    params: dict[str, str | int | float | bool],
    artifact_feature_cols: list[str],
    registered_model_name: str | None = None,
) -> str:
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run() as run:
        for k, v in params.items():
            mlflow.log_param(k, v)
        for k, v in metrics.items():
            mlflow.log_metric(k, v)

        # Feature list as artifact
        features_df = pd.DataFrame({"feature": artifact_feature_cols})
        mlflow.log_text(features_df.to_csv(index=False), artifact_file="features.csv")

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=registered_model_name,
        )

        return run.info.run_id
