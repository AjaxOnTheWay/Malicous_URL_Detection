import numpy as np
import joblib
from pathlib import Path
from detector.ml.feature_engineering import extract_features

_cache = {}


def _get_model_dir():
    return Path(__file__).parent / 'saved_models'


def _load_models():
    global _cache
    if _cache:
        return _cache

    model_dir = _get_model_dir()

    if not (model_dir / 'classifier.pkl').exists():
        raise FileNotFoundError("Model not found! Run: python manage.py train_model")

    from sentence_transformers import SentenceTransformer
    _cache = {
        'classifier': joblib.load(model_dir / 'classifier.pkl'),
        'scaler':     joblib.load(model_dir / 'scaler.pkl'),
        'sbert':      SentenceTransformer(str(model_dir / 'sbert_model')),
    }
    return _cache


def predict(url):
    models = _load_models()

    embedding = models['sbert'].encode([url])
    url_feats = np.array([extract_features(url)], dtype=float)
    X = np.hstack([embedding, url_feats])
    X_scaled = models['scaler'].transform(X)

    label = int(models['classifier'].predict(X_scaled)[0])
    proba = models['classifier'].predict_proba(X_scaled)[0]
    confidence = float(proba[label])
    malicious_prob = float(proba[1])

    if malicious_prob < 0.3:
        risk_level = 'Low'
    elif malicious_prob < 0.6:
        risk_level = 'Medium'
    else:
        risk_level = 'High'

    return {
        'label': label,
        'is_malicious': label == 1,
        'verdict': 'MALICIOUS' if label == 1 else 'SAFE',
        'confidence': round(confidence * 100, 1),
        'safe_probability': round(proba[0] * 100, 1),
        'malicious_probability': round(malicious_prob * 100, 1),
        'risk_level': risk_level,
    }


def is_model_ready():
    return (_get_model_dir() / 'classifier.pkl').exists()