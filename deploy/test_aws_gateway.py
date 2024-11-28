import requests

def test_api_gateway(api_url):
    """
    Função para testar o API Gateway.
    """
    # Dados de exemplo para a requisição
    data = {
        "Country": "United States",
        "City": "San Francisco",
        "Date Joined": "2015-01-01",
        "Investors": "Sequoia Capital, Andreessen Horowitz",
        "Industry": "Software"
    }

    # Envia uma requisição POST para o API Gateway
    response = requests.post(api_url, json=data)

    # Imprime o status e o conteúdo da resposta
    print(f"Status Code: {response.status_code}")
    print("Response:")
    print(response.text)

if __name__ == "__main__":
    api_url = "https://y0w63x5gs6.execute-api.us-east-2.amazonaws.com/prod"
    test_api_gateway(api_url)
