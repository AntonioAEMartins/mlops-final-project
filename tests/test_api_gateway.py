import os
import requests
from dotenv import load_dotenv

load_dotenv()

# Change the endpoint
url_endpoint = os.getenv("AWS_API_URL")

url = f"{url_endpoint}/predict"

# body with person's data
body = {
    "Country": "United States",
    "City": "San Francisco",
    "Year Joined": 2018,
    "Month Joined": 10,
    "Day Joined": 26,
    "Investors": "Venrock, Alibaba Group",
    "Industry": "Artificial intelligence"
}

resp = requests.post(url, json=body)

print(f"status code: {resp.status_code}")
print(f"prediction: {resp.text}")
