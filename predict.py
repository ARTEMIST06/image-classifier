"""Predict a digit with a trained model.

Examples:
    python predict.py --index 0          # classify dataset image #0
    python predict.py --pixels "0,0,5,13,..."   # 64 comma-separated values, 0-16
"""
import argparse
import sys

from image_classifier.model import DEFAULT_MODEL_PATH, load_model, predict_pixels, sample_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--index", type=int, help="index of a built-in dataset image")
    group.add_argument("--pixels", help="64 comma-separated pixel values (0-16)")
    args = parser.parse_args()

    try:
        model = load_model(args.model_path)
        if args.index is not None:
            pixels, true_label = sample_image(args.index)
            prediction = predict_pixels(model, pixels)
            print(f"Dataset image #{args.index}: true label = {true_label}, predicted = {prediction}")
        else:
            pixels = [v for v in args.pixels.replace(" ", "").split(",") if v != ""]
            print(f"Predicted digit: {predict_pixels(model, pixels)}")
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
