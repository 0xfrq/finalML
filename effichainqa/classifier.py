import argparse
import json
import platform
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import cast

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .contracts import Classify, QuestionType
from .data_loader import DATA_DIR, load_train_classifier

LABELS = ("bridge", "comparison")
SEED = 42

TFIDF_CONFIG = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "sublinear_tf": True,
}

LOGREG_CONFIG = {
    "solver": "liblinear",
    "C": 1.0,
    "class_weight": "balanced",
    "max_iter": 1000,
    "random_state": SEED,
}


def train_classifier(output_dir: Path) -> None:
    rows = load_train_classifier()
    questions = [row["question"] for row in rows]
    types = [row["type"] for row in rows]
    counts = Counter(types)
    if set(counts) != set(LABELS):
        raise ValueError(f"Expected both question types, got {dict(counts)}")
    model = Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_CONFIG)),
        ("classifier", LogisticRegression(**LOGREG_CONFIG)),
    ])
    model.fit(questions, types)

    train_file = DATA_DIR / "train_classifier.jsonl"
    metadata = {
        "train_file": "data/hotpotqa/train_classifier.jsonl",
        "train_sha256": sha256(train_file.read_bytes()).hexdigest(),
        "train_count": len(questions),
        "label_counts": dict(counts),
        "seed": SEED,
        "tfidf": TFIDF_CONFIG,
        "logistic_regression": LOGREG_CONFIG,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "classifier.joblib"
    joblib.dump(model, model_path, compress=3)
    (output_dir / "classifier_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Train rows: {len(questions)}. Label counts: {dict(counts)}")
    print(f"Saved model to {model_path}")

def load_classifier(model_path: str | Path) -> Classify:
    model = joblib.load(model_path)

    def classify(question: str) -> QuestionType:
        if not question.strip():
            raise ValueError("Question must not be empty")

        label = str(model.predict([question])[0])
        if label not in LABELS:
            raise ValueError(f"Unexpected question type: {label}")
        return cast(QuestionType, label)
    return classify

def main() -> None:
    parser = argparse.ArgumentParser(description="Train the question type classifier.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    train_classifier(args.output_dir)


if __name__ == "__main__":
    main()