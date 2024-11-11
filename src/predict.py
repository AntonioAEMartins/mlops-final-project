import pandas as pd
import json
import numpy as np
from model import load_model, load_encoder

def predict(event, context):
    try:
        # Check if the body is a string and parse it as JSON if necessary
        if isinstance(event["body"], str):
            body = json.loads(event["body"])
        else:
            body = event["body"]

        # Expected keys to process a unicorn record
        expected_keys = ["Country", "City", "Year Joined", "Month Joined", "Day Joined", "Investors", "Industry"]
        for key in expected_keys:
            if key not in body:
                return {
                    "statusCode": 400,
                    "body": json.dumps({"error": f"Key {key} is missing"}),
                    "headers": {"Content-Type": "application/json"}
                }

        # Load the model and encoders
        model = load_model()
        ohe_country = load_encoder('country_ohe_model.pkl')
        ohe_city = load_encoder('city_ohe_model.pkl')
        mlb_investors = load_encoder('investors_mlb_model.pkl')
        mlb_industry = load_encoder('industry_mlb_model.pkl')

        # Convert the body to a DataFrame for easier processing
        unicorn_data = pd.DataFrame([body])

        # Feature Engineering: Create necessary fields
        unicorn_data['Investor Count'] = unicorn_data['Investors'].apply(lambda x: len(x.split(',')) if pd.notnull(x) else 0)

        # Replace '&' in 'Industry' with ',' to unify separators
        unicorn_data['Industry'] = unicorn_data['Industry'].str.replace('&', ',')

        # Convert the 'Investors' and 'Industry' columns to lists of strings
        unicorn_data['Investors'] = unicorn_data['Investors'].apply(lambda x: x.split(', ') if isinstance(x, str) else ["No Investors"])
        unicorn_data['Industry'] = unicorn_data['Industry'].apply(lambda x: x.split(', ') if isinstance(x, str) else ["No Industry"])

        # Encode categorical fields
        country_ohe = ohe_country.transform([unicorn_data['Country']])
        city_ohe = ohe_city.transform([unicorn_data['City']])
        investors_mlb = mlb_investors.transform(unicorn_data['Investors'])
        industry_mlb = mlb_industry.transform(unicorn_data['Industry'])

        # Combine all feature vectors into a single array
        features = np.concatenate([
            [[body['Year Joined'], body['Month Joined'], body['Day Joined'], unicorn_data['Investor Count'].values[0]]],
            country_ohe,
            city_ohe,
            investors_mlb,
            industry_mlb
        ], axis=1)

        # Make the prediction
        prediction = model.predict(features)[0]

        # Return a successful response with the prediction
        return {
            "statusCode": 200,
            "body": json.dumps({"valuation_prediction": str(prediction)}),
            "headers": {"Content-Type": "application/json"}
        }

    except Exception as e:
        # Log the exception and return an error response
        print(f"Error: {e}")
        return {
            "statusCode": 500,
            "body": json.dumps({"error": "Internal Server Error"}),
            "headers": {"Content-Type": "application/json"}
        }
