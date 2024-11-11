import joblib

def load_encoder(encoder_name):
    return joblib.load(f'{encoder_name}')

def load_model():
    return joblib.load('valuation_model.pkl')
