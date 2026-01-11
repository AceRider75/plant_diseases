import tensorflow as tf
from . import config
import os

def get_data_generators():
    """
    Creates and returns training and validation data generators.
    """
    # Check if data directories exist
    if not os.path.exists(config.TRAIN_DIR) or not os.path.exists(config.VAL_DIR):
        print(f"Warning: Data directories not found at {config.TRAIN_DIR} or {config.VAL_DIR}")
        return None, None

    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        config.TRAIN_DIR,
        target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
        batch_size=config.BATCH_SIZE,
        class_mode=config.CLASS_MODE
    )

    validation_generator = val_datagen.flow_from_directory(
        config.VAL_DIR,
        target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
        batch_size=config.BATCH_SIZE,
        class_mode=config.CLASS_MODE
    )

    return train_generator, validation_generator

def load_image(image_path):
    """
    Loads and preprocesses a single image for inference.
    """
    img = tf.keras.preprocessing.image.load_img(
        image_path, target_size=(config.IMG_HEIGHT, config.IMG_WIDTH)
    )
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0) # Create batch axis
    img_array /= 255.0
    return img_array
