import requests
import json
import argparse

# --- 1. Define the API Endpoint ---
API_URL = "http://127.0.0.1:8000/predict"

# --- 2. Define Your Raw Data (JSON) ---
# This dictionary represents the "Raw" data structure the API expects.
# You can replace the values here with your own raw data.
raw_data = {
    # --- Company Identity ---
    "name": "My New Startup",
    "short_description": "We specialize in high-performance data analytics using AI.",
    "description": "Our platform leverages advanced machine learning to provide real-time insights for enterprise customers, focusing on scalability and ease of use.",
    "categories": "Artificial Intelligence, Big Data, Analytics",
    
    # --- Traction Metrics ---
    "semrush_visits_latest_month": 1200,      # Monthly visits
    "semrush_visits_mom_pct": 10.5,           # Month-over-month growth %
    "social_growth_pct": 3.2,                 # Social media growth %
    
    # --- Engagement (EEV) ---
    "waitlist_cur": 600,                      # Current waitlist size
    "waitlist_prev": 450,                     # Previous month's waitlist
    "beta_cur": 50,                           # Current beta users
    "beta_prev": 10,                          # Previous beta users
    
    # --- Company Stats ---
    "num_funding_rounds": 1,                  # Number of funding rounds
    "num_investors": 2,                       # Number of investors
    "has_website_traffic": 1,                 # 1 for Yes, 0 for No
    
    # --- Proprietary Tech ---
    "ipqwery_num_patent_granted": 0,          # Patents granted
    "ipqwery_num_trademark_registered": 1,    # Trademarks registered
    
    # --- Optional Fields (Can be null/None) ---
    "semrush_global_rank": None,
    "semrush_bounce_rate": None,
    "semrush_visit_duration": None,
    "semrush_visit_pageviews": None
}

def send_prediction(data):
    print("Sending raw data to API...")
    try:
        response = requests.post(API_URL, json=data)
        
        if response.status_code == 200:
            result = response.json()
            print("\n✅ API Response Received:")
            print(json.dumps(result, indent=2))
        else:
            print(f"\n❌ Error {response.status_code}:")
            print(response.text)
            
    except requests.exceptions.ConnectionError:
        print("\n❌ Could not connect to API. Is 'api.py' running?")

if __name__ == "__main__":
    send_prediction(raw_data)
