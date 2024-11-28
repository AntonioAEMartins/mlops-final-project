import pandas as pd
import json
import numpy as np
import os
from model import load_model, load_encoder
import logging
import traceback

# Configure the logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)  # Set the logging level to INFO

# Create a console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)

# Define the logging format
formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
console_handler.setFormatter(formatter)

# Add the handler to the logger
if not logger.handlers:
    logger.addHandler(console_handler)

# Define the base path for the models
BASE_PATH = "/var/task/models/"

def predict(event, context):
    logger.info("Starting prediction function.")
    try:
        # Parse the request body
        if isinstance(event.get("body"), str):
            logger.info("Request body is a string. Parsing JSON.")
            body = json.loads(event["body"])
        else:
            logger.info("Request body is already a JSON object.")
            body = event.get("body", {})
        
        # Define expected keys
        expected_keys = ["Country", "City", "Date Joined", "Investors", "Industry"]
        logger.info(f"Checking for required keys: {expected_keys}")
        missing_keys = [key for key in expected_keys if key not in body]
        if missing_keys:
            error_msg = f"Missing keys in request body: {', '.join(missing_keys)}"
            logger.error(error_msg)
            return {
                "statusCode": 400,
                "body": json.dumps({"error": error_msg}),
                "headers": {"Content-Type": "application/json"}
            }
        
        logger.info("All required keys are present. Loading model and encoders.")
        # Load the model and encoders
        model = load_model(os.path.join(BASE_PATH, 'valuation_model.pkl'))
        ohe_country = load_encoder(os.path.join(BASE_PATH, 'country_ohe_model.pkl'))
        ohe_city = load_encoder(os.path.join(BASE_PATH, 'city_ohe_model.pkl'))
        mlb_investors = load_encoder(os.path.join(BASE_PATH, 'investors_mlb_model.pkl'))
        mlb_industry = load_encoder(os.path.join(BASE_PATH, 'industry_mlb_model.pkl'))
        logger.info("Model and encoders loaded successfully.")
        
        # Convert the request body to a DataFrame
        logger.info("Converting request body to DataFrame.")
        unicorn_data = pd.DataFrame([body])
        
        # Feature Engineering: Calculate 'Company Age (Days)'
        logger.info("Calculating 'Company Age (Days)'.")
        reference_date = pd.to_datetime('2022-09-30')  # Same reference date used in preprocessing
        unicorn_data['Date Joined'] = pd.to_datetime(unicorn_data['Date Joined'], errors='coerce')
        
        # Handle missing 'Date Joined' values
        if unicorn_data['Date Joined'].isnull().any():
            logger.info("Missing 'Date Joined' found. Filling with median date.")
            median_date = pd.to_datetime('2020-01-01')  # Median date used in preprocessing
            unicorn_data['Date Joined'].fillna(median_date, inplace=True)
        
        unicorn_data['Company Age (Days)'] = (reference_date - unicorn_data['Date Joined']).dt.days
        unicorn_data.drop(columns=['Date Joined'], inplace=True)
        logger.info("'Company Age (Days)' calculated and 'Date Joined' column dropped.")
        
        # Standardize separators in 'Industry'
        logger.info("Standardizing separators in 'Industry'.")
        unicorn_data['Industry'] = unicorn_data['Industry'].str.replace('&', ',').str.replace('/', ',')
        
        # Convert 'Investors' and 'Industry' to lists of strings
        logger.info("Converting 'Investors' and 'Industry' to lists of strings.")
        unicorn_data['Investors'] = unicorn_data['Investors'].apply(
            lambda x: [inv.strip() for inv in x.split(',')] if isinstance(x, str) else ["No Investors"]
        )
        unicorn_data['Industry'] = unicorn_data['Industry'].apply(
            lambda x: [ind.strip() for ind in x.split(',')] if isinstance(x, str) else ["No Industry"]
        )
        
        # Limit investors and industries to top N used in preprocessing
        logger.info("Limiting investors and industries to top N categories.")
        top_investors = mlb_investors.classes_
        top_industries = mlb_industry.classes_
        
        unicorn_data['Investors'] = unicorn_data['Investors'].apply(
            lambda x: [inv if inv in top_investors else 'Other' for inv in x]
        )
        unicorn_data['Industry'] = unicorn_data['Industry'].apply(
            lambda x: [ind if ind in top_industries else 'Other' for ind in x]
        )
        
        # Handle 'City' by limiting to top N used in preprocessing
        logger.info("Limiting 'City' to top N categories.")
        top_cities = ohe_city.categories_[0]
        unicorn_data['City'] = unicorn_data['City'].apply(
            lambda x: x if x in top_cities else 'Other'
        )
        
        # Encode categorical fields
        logger.info("Encoding categorical fields.")
        country_ohe_encoded = ohe_country.transform(unicorn_data[['Country']])
        city_ohe_encoded = ohe_city.transform(unicorn_data[['City']])
        investors_mlb_encoded = mlb_investors.transform(unicorn_data['Investors'])
        industry_mlb_encoded = mlb_industry.transform(unicorn_data['Industry'])
        logger.info("Categorical fields encoded successfully.")
        
        # Combine all feature vectors into a single array
        logger.info("Combining all feature vectors into a single array for prediction.")
        features = np.concatenate([
            unicorn_data[['Company Age (Days)']].values,
            country_ohe_encoded,
            city_ohe_encoded,
            investors_mlb_encoded,
            industry_mlb_encoded
        ], axis=1)
        
        # Make the prediction
        logger.info("Making prediction using the loaded model.")
        prediction = model.predict(features)[0]
        logger.info(f"Prediction successful: Valuation ($B) = {prediction}")
        
        # Prepare the response
        response = {
            "statusCode": 200,
            "body": json.dumps({"valuation_prediction": str(prediction)}),
            "headers": {"Content-Type": "application/json"}
        }
        logger.info("Returning successful response.")
        return response
    
    except Exception as e:
        # Log the exception with stack trace
        logger.error("An error occurred during prediction.")
        logger.error(f"Error: {e}")
        logger.error(traceback.format_exc())
        return {
            "statusCode": 500,
            "body": json.dumps({"error": "Internal Server Error"}),
            "headers": {"Content-Type": "application/json"}
        }

def lambda_handler(event, context):
    return predict(event, context)
