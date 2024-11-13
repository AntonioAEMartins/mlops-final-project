import requests
import json

url = "http://localhost:9500/2015-03-31/functions/function/invocations"
data = {"body": {"Country": "United States",
"City": "San Francisco",
"Year Joined": 2018,
"Month Joined": 10,
"Day Joined": 26,
"Investors": "Venrock, Alibaba Group",
"Industry": "Artificial intelligence"}}

response = requests.post(url, json=data, timeout=2)

response_json = response.json()

print(f"Status code: {response.status_code}")
print("Response:")
print(json.dumps(response_json, indent=4))
