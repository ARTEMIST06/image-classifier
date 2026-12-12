"""Train the digit classifier and save it to models/digits_svc.pkl.

Usage: python train.py [--model-path PATH] [--test-size 0.2]
"""
import argparse

from image_classifier.model import DEFAULT_MODEL_PATH, metrics_json, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    _model, metrics, report = train(args.model_path, args.test_size)
    print("Held-out test metrics:")
    print(metrics_json(metrics))
    print("\nClassification report:\n")
    print(report)
    print(f"Model saved to {args.model_path}")


if __name__ == "__main__":
    main()
