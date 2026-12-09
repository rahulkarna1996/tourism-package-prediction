import os
import json
import joblib
import mlflow
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download, HfApi, create_repo
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, classification_report)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DATA_REPO = "rahulkarna/tourism-package-data"
MODEL_REPO = "rahulkarna/tourism-package-model"
TOKEN = os.getenv("HF_TOKEN")
MODEL_DIR = "tourism_project/model_building"
os.makedirs(MODEL_DIR, exist_ok=True)

train = pd.read_csv(hf_hub_download(DATA_REPO, "train.csv", repo_type="dataset", token=TOKEN))
test = pd.read_csv(hf_hub_download(DATA_REPO, "test.csv", repo_type="dataset", token=TOKEN))
X_train, y_train = train.drop(columns="ProdTaken"), train["ProdTaken"]
X_test, y_test = test.drop(columns="ProdTaken"), test["ProdTaken"]

num_cols = ["Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting", "NumberOfFollowups",
            "PreferredPropertyStar", "NumberOfTrips", "Passport", "OwnCar",
            "NumberOfChildrenVisiting", "MonthlyIncome", "PitchSatisfactionScore"]
cat_cols = ["TypeofContact", "Occupation", "Gender", "MaritalStatus", "Designation", "ProductPitched"]

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
])

pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
models = {
    "RandomForest": (RandomForestClassifier(random_state=42, class_weight="balanced"),
                     {"clf__n_estimators": [100, 200], "clf__max_depth": [10, 20, None],
                      "clf__min_samples_leaf": [1, 2]}),
    "GradientBoosting": (GradientBoostingClassifier(random_state=42),
                         {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1],
                          "clf__max_depth": [3, 5]}),
    "XGBoost": (XGBClassifier(random_state=42, eval_metric="logloss", scale_pos_weight=pos_weight,
                              n_jobs=1),
                {"clf__n_estimators": [100, 200], "clf__max_depth": [3, 5],
                 "clf__learning_rate": [0.05, 0.1]}),
}

def metrics(model, X, y, prefix):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {f"{prefix}_accuracy": accuracy_score(y, pred),
            f"{prefix}_precision": precision_score(y, pred, zero_division=0),
            f"{prefix}_recall": recall_score(y, pred),
            f"{prefix}_f1": f1_score(y, pred),
            f"{prefix}_roc_auc": roc_auc_score(y, proba)}

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("tourism-package-prediction")

results, best = [], {"cv_f1": -1}
with mlflow.start_run(run_name="model_comparison"):
    for name, (clf, grid) in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        with mlflow.start_run(run_name=name, nested=True):
            gs = GridSearchCV(pipe, grid, scoring="f1", cv=3, n_jobs=-1)
            gs.fit(X_train, y_train)
            # log every tuned parameter combination as its own tracked run
            for params, score in zip(gs.cv_results_["params"], gs.cv_results_["mean_test_score"]):
                with mlflow.start_run(run_name=f"{name}_trial", nested=True):
                    mlflow.log_params({k.replace("clf__", ""): v for k, v in params.items()})
                    mlflow.log_metric("cv_f1", float(score))
            m = gs.best_estimator_
            row = {"model": name, "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
                   "cv_f1": float(gs.best_score_)}
            row.update(metrics(m, X_train, y_train, "train"))
            row.update(metrics(m, X_test, y_test, "test"))
            mlflow.log_params(row["best_params"])
            mlflow.log_metrics({k: float(v) for k, v in row.items() if k.startswith(("train_", "test_", "cv_"))})
            results.append(row)
            print(f"{name}: CV F1={row['cv_f1']:.3f} | test F1={row['test_f1']:.3f} | "
                  f"test recall={row['test_recall']:.3f} | test ROC-AUC={row['test_roc_auc']:.3f}")
            if row["cv_f1"] > best["cv_f1"]:
                best = {"cv_f1": row["cv_f1"], "test_f1": row["test_f1"], "name": name, "model": m}
    mlflow.log_param("best_model", best["name"])

print("\nBest model selected by CV F1: {} (CV F1 = {:.3f}; holdout test F1 = {:.3f})".format(best["name"], best["cv_f1"], best["test_f1"]))
print("\nTrain report:\n", classification_report(y_train, best["model"].predict(X_train)))
print("Test report:\n", classification_report(y_test, best["model"].predict(X_test)))

model_path = f"{MODEL_DIR}/best_tourism_model.joblib"
joblib.dump(best["model"], model_path)
with open(f"{MODEL_DIR}/results.json", "w") as f:
    json.dump({"best_model": best["name"], "results": results}, f, indent=2, default=str)

if TOKEN:
    create_repo(MODEL_REPO, repo_type="model", exist_ok=True, private=False, token=TOKEN)
    HfApi(token=TOKEN).upload_file(path_or_fileobj=model_path, path_in_repo="best_tourism_model.joblib",
                                   repo_id=MODEL_REPO, repo_type="model")
    print(f"Model registered at https://huggingface.co/{MODEL_REPO}")
else:
    print("HF_TOKEN not set - skipped model registration.")
