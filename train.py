from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "fake_job_postings.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "fake_job_model.joblib"

TEXT_COLUMNS = ["title", "company_profile", "description", "requirements", "benefits"]

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Download the Kaggle dataset and save it as data/fake_job_postings.csv."
        )

    df = pd.read_csv(DATA_PATH)
    required = TEXT_COLUMNS + ["fraudulent"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required dataset columns: {missing}")

    df = df[required].copy()
    df["fraudulent"] = pd.to_numeric(df["fraudulent"], errors="coerce")
    df = df.dropna(subset=["fraudulent"])
    df["fraudulent"] = df["fraudulent"].astype(int)
    df["text"] = df[TEXT_COLUMNS].fillna("").astype(str).agg(" ".join, axis=1)
    df = df[df["text"].str.strip().ne("")]

    X = df["text"]
    y = df["fraudulent"]
    if y.nunique() < 2:
        raise ValueError("The dataset must contain both classes: 0 and 1.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_features=50000,
                                  ngram_range=(1, 2), min_df=2)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=["Real", "Fraudulent"],
                                zero_division=0))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved model to: {MODEL_PATH}")

    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, display_labels=["Real", "Fraudulent"], cmap="Blues"
    )
    plt.title("Fake Job Posting Detection - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(ROOT / "confusion_matrix.png", dpi=150)
    print(f"Saved confusion matrix to: {ROOT / 'confusion_matrix.png'}")

if __name__ == "__main__":
    main()
