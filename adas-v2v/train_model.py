"""
Train several models on the synthetic dataset, compare them, keep the best.
Run:  python train_model.py
"""
import json, os, time
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CAT, FEATURES, LABELS, NUM_ALL, add_features

df = pd.read_csv("data/indian_roads_adas.csv")
X, y = add_features(df[FEATURES]), df["risk_level"].values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)


def prep():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ("num", StandardScaler(), NUM_ALL),
    ])


candidates = {
    "Logistic Regression": LogisticRegression(max_iter=600),
    "Random Forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=42),
    "Extra Trees": ExtraTreesClassifier(n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=42),
    "Hist Gradient Boosting": HistGradientBoostingClassifier(max_iter=250, learning_rate=.1, random_state=42),
}

results, best_name, best_pipe, best_f1 = [], None, None, -1
for name, clf in candidates.items():
    pipe = Pipeline([("prep", prep()), ("clf", clf)])
    t = time.time()
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    row = dict(model=name,
               accuracy=round(accuracy_score(yte, pred), 4),
               macro_f1=round(f1_score(yte, pred, average="macro"), 4),
               emergency_recall=round(recall_score(yte, pred, labels=[3], average=None)[0], 4),
               train_seconds=round(time.time() - t, 1))
    results.append(row)
    print(row)
    if row["macro_f1"] > best_f1:
        best_name, best_pipe, best_f1 = name, pipe, row["macro_f1"]

pred = best_pipe.predict(Xte)
importances = []
clf = best_pipe.named_steps["clf"]
if hasattr(clf, "feature_importances_"):
    names = best_pipe.named_steps["prep"].get_feature_names_out()
    top = np.argsort(clf.feature_importances_)[::-1][:15]
    importances = [dict(feature=str(names[i]).split("__")[-1], importance=round(float(clf.feature_importances_[i]), 4)) for i in top]

os.makedirs("model", exist_ok=True)
joblib.dump(best_pipe, "model/best_model.joblib", compress=3)
metrics = dict(
    rows=len(df), best_model=best_name, models=results, labels=LABELS,
    class_share=df.risk_label.value_counts(normalize=True).round(3).to_dict(),
    confusion_matrix=confusion_matrix(yte, pred).tolist(),
    report=classification_report(yte, pred, target_names=LABELS, output_dict=True),
    top_features=importances,
)
json.dump(metrics, open("model/metrics.json", "w"), indent=2)
print(f"\nBest model: {best_name} (macro-F1 {best_f1}) -> model/best_model.joblib")
