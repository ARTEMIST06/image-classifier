# Image Classifier — Handwritten Digits

Trains a scikit-learn classifier on images of handwritten digits and
predicts the digit in a new image. It uses scikit-learn's built-in
`load_digits` dataset (1,797 greyscale 8×8 images, bundled with the
library), so everything runs offline with no downloads and no API keys.

## Features

- **Training pipeline** — stratified train/test split, feature scaling,
  and an RBF-kernel SVC in one scikit-learn `Pipeline`.
- **Honest evaluation** — accuracy and a per-class classification
  report on a held-out test split the model never trained on.
- **Model persistence** — the trained pipeline is saved with `pickle`
  to `models/digits_svc.pkl` (git-ignored; retrain to regenerate it).
- **Prediction CLI** — classify a built-in dataset image by index, or
  supply your own 64 pixel values (8×8, each 0–16), with input
  validation.
- **Tests** — training accuracy sanity check plus prediction
  input-validation tests.

## Tech stack

- Python 3.10+
- scikit-learn (dataset, `SVC`, `StandardScaler`, metrics)
- NumPy (scikit-learn dependency, pinned for clarity)

## Setup and run

```bash
git clone https://github.com/ARTEMIST06/image-classifier.git
cd image-classifier
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py                  # trains, prints metrics, saves the model
python predict.py --index 0      # classify dataset image #0
python predict.py --index 42
```

Custom image (64 comma-separated pixel values, row by row, 0 = white,
16 = black):

```bash
python predict.py --pixels "0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,..."
```

## Tests

```bash
python -m unittest discover -s tests -v
# or, if pytest is installed:
python -m pytest -q
```

## Project structure

```
image-classifier/
├── image_classifier/
│   ├── __init__.py
│   └── model.py     # data loading, training, save/load, prediction
├── tests/
│   └── test_classifier.py
├── train.py         # CLI: train + evaluate + save
├── predict.py       # CLI: predict one image
└── requirements.txt
```

## Honest scope

This is a classical-ML baseline on a small, clean, built-in dataset —
not a deep-learning model and not trained on real-world photos. The
8×8 images are far simpler than, say, MNIST (28×28) or camera images.
The value of the repo is the complete, runnable loop: data → split →
train → evaluate on held-out data → save → predict, with tests.
Swapping in MNIST or a CNN would be the natural next step.
