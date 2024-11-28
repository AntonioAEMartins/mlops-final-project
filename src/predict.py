import pandas as pd
import json
import numpy as np
from model import load_model, load_encoder

def predict(event, context):
    try:
        # Verificar se o corpo é uma string e analisar como JSON se necessário
        if isinstance(event["body"], str):
            body = json.loads(event["body"])
        else:
            body = event["body"]

        # Chaves esperadas para processar o registro
        expected_keys = ["Country", "City", "Year Joined", "Month Joined", "Day Joined", "Investors", "Industry"]
        for key in expected_keys:
            if key not in body:
                return {
                    "statusCode": 400,
                    "body": json.dumps({"error": f"Key {key} is missing"}),
                    "headers": {"Content-Type": "application/json"}
                }

        # Carregar o modelo e os codificadores
        model = load_model()
        ohe_country = load_encoder('country_ohe_model.pkl')
        ohe_city = load_encoder('city_ohe_model.pkl')
        mlb_investors = load_encoder('investors_mlb_model.pkl')
        mlb_industry = load_encoder('industry_mlb_model.pkl')

        # Converter o corpo em um DataFrame para facilitar o processamento
        unicorn_data = pd.DataFrame([body])

        # Unificar separadores em 'Industry'
        unicorn_data['Industry'] = unicorn_data['Industry'].str.replace('&', ',')

        # Converter colunas para listas de strings
        unicorn_data['Investors'] = unicorn_data['Investors'].apply(
            lambda x: x.split(', ') if isinstance(x, str) else ["No Investors"]
        )
        unicorn_data['Industry'] = unicorn_data['Industry'].apply(
            lambda x: x.split(', ') if isinstance(x, str) else ["No Industry"]
        )

        # Codificar campos categóricos
        country_ohe = ohe_country.transform(unicorn_data[['Country']])
        city_ohe = ohe_city.transform(unicorn_data[['City']])
        investors_mlb = mlb_investors.transform(unicorn_data['Investors'])
        industry_mlb = mlb_industry.transform(unicorn_data['Industry'])

        # Combinar todos os vetores de features em um único array
        features = np.concatenate([
            unicorn_data[['Year Joined', 'Month Joined', 'Day Joined']].values,
            country_ohe,
            city_ohe,
            investors_mlb,
            industry_mlb
        ], axis=1)

        # Fazer a previsão
        prediction = model.predict(features)[0]

        # Retornar uma resposta bem-sucedida com a previsão
        return {
            "statusCode": 200,
            "body": json.dumps({"valuation_prediction": str(prediction)}),
            "headers": {"Content-Type": "application/json"}
        }

    except Exception as e:
        # Registrar a exceção e retornar uma resposta de erro
        print(f"Error: {e}")
        return {
            "statusCode": 500,
            "body": json.dumps({"error": "Internal Server Error"}),
            "headers": {"Content-Type": "application/json"}
        }
