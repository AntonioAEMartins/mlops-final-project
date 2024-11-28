import pandas as pd
import json
import numpy as np
from model import load_model, load_encoder
import datetime

def predict(event, context):
    try:
        # Verificar se o corpo é uma string e analisar como JSON se necessário
        if isinstance(event["body"], str):
            body = json.loads(event["body"])
        else:
            body = event["body"]

        # Chaves esperadas para processar o registro
        expected_keys = ["Country", "City", "Date Joined", "Investors", "Industry"]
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

        # Feature Engineering: Calcular 'Company Age (Days)'
        reference_date = pd.to_datetime('2022-09-30')  # Mesma data de referência usada no pré-processamento
        unicorn_data['Date Joined'] = pd.to_datetime(unicorn_data['Date Joined'], errors='coerce')

        # Tratar valores ausentes em 'Date Joined'
        if unicorn_data['Date Joined'].isnull().any():
            median_date = pd.to_datetime('2020-01-01')  # Data mediana usada no pré-processamento
            unicorn_data['Date Joined'].fillna(median_date, inplace=True)

        unicorn_data['Company Age (Days)'] = (reference_date - unicorn_data['Date Joined']).dt.days
        unicorn_data.drop(columns=['Date Joined'], inplace=True)

        # Unificar separadores em 'Industry'
        unicorn_data['Industry'] = unicorn_data['Industry'].str.replace('&', ',').str.replace('/', ',')

        # Converter colunas para listas de strings
        unicorn_data['Investors'] = unicorn_data['Investors'].apply(
            lambda x: [inv.strip() for inv in x.split(',')] if isinstance(x, str) else ["No Investors"]
        )
        unicorn_data['Industry'] = unicorn_data['Industry'].apply(
            lambda x: [ind.strip() for ind in x.split(',')] if isinstance(x, str) else ["No Industry"]
        )

        # Limitar investidores e indústrias aos top N usados no pré-processamento
        # Carregar listas de top investidores e indústrias do pré-processamento ou definir aqui
        top_investors = mlb_investors.classes_
        top_industries = mlb_industry.classes_

        unicorn_data['Investors'] = unicorn_data['Investors'].apply(
            lambda x: [inv if inv in top_investors else 'Other' for inv in x]
        )
        unicorn_data['Industry'] = unicorn_data['Industry'].apply(
            lambda x: [ind if ind in top_industries else 'Other' for ind in x]
        )

        # Tratar a coluna 'City' limitando aos top N
        top_cities = ohe_city.categories_[0]
        unicorn_data['City'] = unicorn_data['City'].apply(
            lambda x: x if x in top_cities else 'Other'
        )

        # Codificar campos categóricos
        country_ohe = ohe_country.transform(unicorn_data[['Country']])
        city_ohe = ohe_city.transform(unicorn_data[['City']])
        investors_mlb = mlb_investors.transform(unicorn_data['Investors'])
        industry_mlb = mlb_industry.transform(unicorn_data['Industry'])

        # Combinar todos os vetores de features em um único array
        features = np.concatenate([
            unicorn_data[['Company Age (Days)']].values,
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
