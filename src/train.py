import tensorflow as tf
from . import config
from . import data_loader
from . import model
from . import utils
import os

def train():
    """
    Trains the plant disease detection model.
    """
    train_generator, val_generator = data_loader.get_data_generators()
    
    if train_generator is None or val_generator is None:
        print("Error: Data generators could not be created. Check data directories.")
        return

    num_classes = train_generator.num_classes
    print(f"Detected {num_classes} classes: {list(train_generator.class_indices.keys())}")

    plant_model = model.create_model(num_classes)
    
    print("Starting training...")
    history = plant_model.fit(
        train_generator,
        epochs=config.EPOCHS,
        validation_data=val_generator
    )
    
    print(f"Saving model to {config.MODEL_SAVE_PATH}")
    plant_model.save(config.MODEL_SAVE_PATH)
    
    print(f"Saving class indices to {config.CLASS_INDICES_PATH}")
    utils.save_json(train_generator.class_indices, config.CLASS_INDICES_PATH)
    
    print("Training complete.")

if __name__ == "__main__":
    train()
