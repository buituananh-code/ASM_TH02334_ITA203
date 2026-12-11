"""Train, evaluate, and export the Order Priority ML Pipeline (.pkl)."""

import csv
import json
import sys
import time
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.text_utils import normalize_text
from data.generate_dataset import main as generate_dataset_main

DATASET_PATH = PROJECT_ROOT / "data" / "orders_dataset.csv"
MODEL_OUTPUT_PATH = PROJECT_ROOT / "ml" / "order_priority_model.pkl"
METRICS_OUTPUT_PATH = PROJECT_ROOT / "ml" / "model_metrics.json"


def load_dataset(path: Path) -> tuple[list[str], list[str]]:
    """Load and preprocess product descriptions and priority labels from CSV."""
    if not path.exists():
        generate_dataset_main()

    texts: list[str] = []
    labels: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = normalize_text(row["product_description"])
            if cleaned:
                texts.append(cleaned)
                labels.append(row["priority"])
    return texts, labels


def build_candidates() -> list[tuple[str, str, str, Pipeline]]:
    """Build candidate Pipelines pairing vectorizers with the 3 required classifiers."""
    vectorizers = [
        ("TfidfVectorizer", lambda: TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, max_features=8000)),
        ("CountVectorizer", lambda: CountVectorizer(ngram_range=(1, 2), min_df=1, max_features=8000)),
    ]
    classifiers = [
        ("LogisticRegression", lambda: LogisticRegression(C=4.0, max_iter=1000, random_state=42)),
        ("RandomForestClassifier", lambda: RandomForestClassifier(n_estimators=180, random_state=42)),
        ("DecisionTreeClassifier", lambda: DecisionTreeClassifier(max_depth=30, random_state=42)),
    ]

    candidates = []
    for vec_name, vec_fn in vectorizers:
        for clf_name, clf_fn in classifiers:
            pipeline = Pipeline([
                ("vectorizer", vec_fn()),
                ("classifier", clf_fn()),
            ])
            candidates.append((f"{vec_name} + {clf_name}", vec_name, clf_name, pipeline))
    return candidates


def train_and_evaluate() -> None:
    texts, labels = load_dataset(DATASET_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    best_entry = None
    best_pipeline = None
    best_score = -1.0

    for name, vec_name, clf_name, pipeline in build_candidates():
        t0 = time.perf_counter()
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_macro")
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        acc = round(float(accuracy_score(y_test, preds)), 4)
        f1 = round(float(f1_score(y_test, preds, average="macro")), 4)
        cv_mean = round(float(cv_scores.mean()), 4)
        report = classification_report(y_test, preds, output_dict=True)

        entry = {
            "name": name,
            "vectorizer": vec_name,
            "classifier": clf_name,
            "test_accuracy": acc,
            "test_f1_macro": f1,
            "cv_f1_macro_mean": cv_mean,
            "train_eval_ms": elapsed_ms,
            "classification_report": report,
        }
        results.append(entry)
        print(f"[{name}] Acc={acc:.4f} | F1={f1:.4f} | CV5-F1={cv_mean:.4f} | {elapsed_ms}ms")

        # Prefer higher F1, then faster/lighter model on tie
        if f1 > best_score:
            best_score = f1
            best_entry = entry
            best_pipeline = pipeline

    assert best_pipeline is not None and best_entry is not None

    # Refit best pipeline on full dataset for production inference
    best_pipeline.fit(texts, labels)
    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_OUTPUT_PATH, compress=3, protocol=4)

    summary = {
        "dataset_size": len(texts),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "classes": sorted(list(set(labels))),
        "selected_model": best_entry["name"],
        "selected_vectorizer": best_entry["vectorizer"],
        "selected_classifier": best_entry["classifier"],
        "selected_test_accuracy": best_entry["test_accuracy"],
        "selected_test_f1_macro": best_entry["test_f1_macro"],
        "selected_cv_f1_macro": best_entry["cv_f1_macro_mean"],
        "benchmarks": results,
    }
    METRICS_OUTPUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved best model ({best_entry['name']}) -> {MODEL_OUTPUT_PATH}")
    print(f"Saved metrics -> {METRICS_OUTPUT_PATH}")


if __name__ == "__main__":
    train_and_evaluate()
