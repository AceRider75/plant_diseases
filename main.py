import argparse
from src import train
from src import predict

def main():
    parser = argparse.ArgumentParser(description="Plant Disease Analysis Framework")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train the model")

    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Predict class for an image")
    predict_parser.add_argument("image_path", type=str, help="Path to the image file")

    args = parser.parse_args()

    if args.command == "train":
        train.train()
    elif args.command == "predict":
        result = predict.predict(args.image_path)
        if result:
            class_name, confidence = result
            print(f"Predicted Disease: {class_name}, Confidence: {confidence:.2f}")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
