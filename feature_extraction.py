from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
import numpy as np

def extract_features(images):
    base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')

    features = base_model.predict(images, verbose=1)
    return features