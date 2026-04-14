import os
import sys
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from detector.ml.feature_engineering import extract_features_batch


def get_model_dir():
    model_dir = Path(__file__).parent / 'saved_models'
    model_dir.mkdir(exist_ok=True)
    return model_dir


def train(csv_path=None, verbose=True):
    if csv_path is None:
        project_root = Path(__file__).parent.parent.parent
        csv_path = project_root / 'data' / 'phishing_urls.csv'

    if verbose:
        print(f"[1/6] Loading dataset from: {csv_path}")

    df = pd.read_csv(csv_path).dropna()
    urls = df['url'].tolist()
    labels = df['label'].tolist()

    if verbose:
        print(f"      Total: {len(df)} | Safe: {labels.count(0)} | Malicious: {labels.count(1)}")
        print("[2/6] Loading Sentence-BERT...")

    from sentence_transformers import SentenceTransformer
    sbert = SentenceTransformer('all-MiniLM-L6-v2')

    if verbose:
        print("[3/6] Generating SBERT embeddings...")
    sbert_embeddings = sbert.encode(urls, show_progress_bar=verbose)

    if verbose:
        print("[4/6] Extracting URL features...")
    url_features = np.array(extract_features_batch(urls), dtype=float)

    X = np.hstack([sbert_embeddings, url_features])
    y = np.array(labels)

    if verbose:
        print(f"      Combined feature size: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if verbose:
        print("[5/6] Training Random Forest...")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced',
    )
    clf.fit(X_train_scaled, y_train)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clf, scaler.transform(X), y, cv=cv, scoring='accuracy')

    predictions = clf.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, predictions)

    if verbose:
        print(f"\n✅ Test Accuracy:  {accuracy * 100:.2f}%")
        print(f"   CV Accuracy:    {cv_scores.mean() * 100:.2f}% ± {cv_scores.std() * 100:.2f}%")
        print("\n" + classification_report(y_test, predictions, target_names=['Safe', 'Malicious']))

    if verbose:
        print("[6/6] Saving models...")

    model_dir = get_model_dir()
    joblib.dump(clf, model_dir / 'classifier.pkl')
    joblib.dump(scaler, model_dir / 'scaler.pkl')
    sbert.save(str(model_dir / 'sbert_model'))

    if verbose:
        print(f"      Saved to: {model_dir}")

    return {
        'accuracy': accuracy,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
    }


if __name__ == '__main__':
    train()