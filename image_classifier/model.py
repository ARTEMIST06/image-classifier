"""Train / evaluate / persist a handwritten-digit image classifier.

Dataset: scikit-learn's built-in ``load_digits`` — 1,797 greyscale
8x8 images of handwritten digits (0-9), bundled with scikit-learn, so
training runs offline with no downloads. Each image is flattened to
64 pixel features (values 0-16) and classified with an SVC.
"""
import json
import os
import pickle

from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DEFAULT_MODEL_PATH = os.path.join("models", "digits_svc.pkl")
RANDOM_STATE = 42


def load_data(test_size=0.2):
    """Return (X_train, X_test, y_train, y_test, feature_names)."""
    digits = load_digits()
    X, y = digits.data, digits.target  # X: (1797, 64), y: digits 0-9
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test


def build_model():
    """Scaler + RBF-kernel SVC, as one pipeline so predict is one call."""
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale"))


def train(model_path=DEFAULT_MODEL_PATH, test_size=0.2):
    """Train, evaluate on the held-out split, save the model, return metrics."""
    X_train, X_test, y_train, y_test = load_data(test_size)
    model = build_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "features_per_image": int(X_train.shape[1]),
        "classes": sorted(int(c) for c in set(y_train)),
    }
    report = classification_report(y_test, predictions, digits=3)
    save_model(model, model_path)
    return model, metrics, report


def save_model(model, model_path=DEFAULT_MODEL_PATH):
    directory = os.path.dirname(os.path.abspath(model_path))
    os.makedirs(directory, exist_ok=True)
    with open(model_path, "wb") as fh:
        pickle.dump(model, fh)
    return model_path


def load_model(model_path=DEFAULT_MODEL_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No trained model at {model_path!r}. Run `python train.py` first."
        )
    with open(model_path, "rb") as fh:
        return pickle.load(fh)


def predict_pixels(model, pixels):
    """Predict one digit from a flat sequence of 64 pixel values (0-16)."""
    values = [float(v) for v in pixels]
    if len(values) != 64:
        raise ValueError(f"expected 64 pixel values (8x8 image), got {len(values)}")
    if any(v < 0 or v > 16 for v in values):
        raise ValueError("pixel values must be in the range 0-16")
    return int(model.predict([values])[0])


def sample_image(index):
    """Return (pixels, true_label) for one image from the built-in dataset."""
    digits = load_digits()
    if not 0 <= index < len(digits.data):
        raise ValueError(f"index must be between 0 and {len(digits.data) - 1}")
    return digits.data[index].tolist(), int(digits.target[index])


def metrics_json(metrics):
    return json.dumps(metrics, indent=2)
