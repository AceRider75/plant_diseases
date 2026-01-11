import tensorflow as tf
import numpy as np
from . import config
from . import data_loader
from . import utils
import os

def predict(image_path):
    """
    Predicts the class of a given image.
    """
    if not os.path.exists(config.MODEL_SAVE_PATH):
        print(f"Error: Model not found at {config.MODEL_SAVE_PATH}. Please train the model first.")
        return None

    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return None

    print(f"Loading model from {config.MODEL_SAVE_PATH}...")
    model = tf.keras.models.load_model(config.MODEL_SAVE_PATH)
    
    print(f"Processing image {image_path}...")
    img_array = data_loader.load_image(image_path)
    
    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions[0])
    confidence = np.max(predictions[0])
    
    class_indices = utils.load_json(config.CLASS_INDICES_PATH)
    predicted_class_name = "Unknown"
    
    if class_indices:
        # Invert the dictionary: {name: index} -> {index: name}
        index_to_class = {v: k for k, v in class_indices.items()}
        predicted_class_name = index_to_class.get(predicted_class_index, "Unknown")
    
    return predicted_class_name, confidence

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        predict(sys.argv[1])
    else:
        print("Usage: python src/predict.py <image_path>")
