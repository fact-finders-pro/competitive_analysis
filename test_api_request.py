import requests
import json

url = "http://127.0.0.1:8000/predict"

payload = {
    "name": "Test Company AI",
    "short_description": "AI for testing APIs",
    "description": "A company that tests AI APIs",
    "categories": "Artificial Intelligence",
    "semrush_visits_latest_month": 5000,
    "semrush_visits_mom_pct": 10,
    "social_growth_pct": 5,
    "has_website_traffic": 1,
    "num_funding_rounds": 2,
    "num_investors": 5,
    "ipqwery_num_patent_granted": 1,
    "ipqwery_num_trademark_registered": 1
}

try:
    response = requests.post(url, json=payload)
    print(f"Status Code: {response.status_code}")
    print("Response JSON:")
    print(json.dumps(response.json(), indent=2))
except Exception as e:
    print(f"Request failed: {e}")
