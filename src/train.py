import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from src.config import (
    CAT_COLS,
    DATA_PATH,
    DECISION_THRESHOLD,
    MODEL_DIR,
    MODEL_PATH,
    NUM_COLS,
    RANDOM_STATE,
    TARGET_COL,
)


def load_and_clean_data(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop_duplicates().copy()
    df = df[df["person_age"] <= 100]
    df = df[df["person_emp_length"].isna() | (df["person_emp_length"] <= 60)]

    # Guardrails so corrupted rows never silently reach training
    assert df["person_age"].max() <= 100, "Found impossible person_age > 100"
    assert df["person_emp_length"].max() <= 60, "Found impossible person_emp_length > 60"
    return df


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median", add_indicator=True), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ]
    )
    model = XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def train() -> None:
    df = load_and_clean_data(DATA_PATH)
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    # Exact same 80/20 split as Cell 5 & Cell 10 in the notebook
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train_val, y_train_val)

    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= DECISION_THRESHOLD).astype(int)
    metrics = {
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "f1": round(float(f1_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds)), 4),
        "recall": round(float(recall_score(y_test, preds)), 4),
        "threshold": DECISION_THRESHOLD,
    }

    preprocessor = pipeline.named_steps["preprocess"]
    feature_names = [
        name.replace("num__", "").replace("cat__", "")
        for name in preprocessor.get_feature_names_out()
    ]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "threshold": DECISION_THRESHOLD,
        "feature_names": feature_names,
        "metrics": metrics,
    }
    joblib.dump(artifact, MODEL_PATH)

    print("Training complete. Held-out test metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    print(f"Saved model bundle to: {MODEL_PATH}")


if __name__ == "__main__":
    train()