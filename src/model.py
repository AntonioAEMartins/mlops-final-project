import joblib
import os

def load_encoder(encoder_path):
    """
    Loads the encoder from the specified path.
    
    :param encoder_path: Full path to the encoder file.
    :return: The loaded encoder object.
    """
    if not os.path.exists(encoder_path):
        raise FileNotFoundError(f"Encoder file not found: {encoder_path}")
    return joblib.load(encoder_path)

def load_model(model_path):
    """
    Loads the machine learning model from the specified path.
    
    :param model_path: Full path to the model file.
    :return: The loaded model object.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return joblib.load(model_path)
