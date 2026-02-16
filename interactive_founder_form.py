import requests
import json
import os

API_URL = "http://127.0.0.1:8000/predict"

def get_input(prompt, default=None, cast_type=str):
    value = input(f"{prompt} (default: {default}): ")
    if not value:
        return default
    try:
        return cast_type(value)
    except ValueError:
        print(f"Invalid input. Using default {default}")
        return default

def main():
    print("--- Competitive Analysis Founder Form ---")
    print("Please enter your startup's details below.\n")

    # Basic Info
    name = get_input("Company Name", "MyStartup")
    short_desc = get_input("Short Description", "AI-powered automation tool")
    desc = get_input("Full Description", "A platform that uses generative AI to automate workflows for small businesses.")
    categories = get_input("Categories (comma separated)", "Artificial Intelligence, SaaS, B2B")

    print("\n--- Traction & Metrics ---")
    visits = get_input("Monthly Website Visits", 1000, int)
    visits_mom = get_input("Website Visits MoM Growth (%)", 5.0, float)
    social_growth = get_input("Social Media Growth (%)", 2.0, float)
    
    print("\n--- EEV Metrics (Product Engagement) ---")
    waitlist_cur = get_input("Current Waitlist Size", 500, int)
    waitlist_prev = get_input("Previous Waitlist Size (Month Ago)", 400, int)
    beta_cur = get_input("Current Beta Users", 50, int)
    beta_prev = get_input("Previous Beta Users", 10, int)

    print("\n--- Company Stats ---")
    funding_rounds = get_input("Number of Funding Rounds", 1, int)
    investors = get_input("Number of Investors", 2, int)
    has_traffic = get_input("Has Website Traffic? (1=Yes, 0=No)", 1, int)
    
    print("\n--- Proprietary Tech ---")
    patents = get_input("Patents Granted", 0, int)
    trademarks = get_input("Trademarks Registered", 0, int)
    
    print("\n--- AI Analysis ---")
    openai_key = get_input("OpenAI API Key (optional, press Enter to skip)", "")

    # Construct Payload
    payload = {
        "name": name,
        "short_description": short_desc,
        "description": desc,
        "categories": categories,
        "semrush_visits_latest_month": visits,
        "semrush_visits_mom_pct": visits_mom,
        "social_growth_pct": social_growth,
        "waitlist_cur": waitlist_cur,
        "waitlist_prev": waitlist_prev,
        "beta_cur": beta_cur,
        "beta_prev": beta_prev,
        "num_funding_rounds": funding_rounds,
        "num_investors": investors,
        "has_website_traffic": has_traffic,
        "ipqwery_num_patent_granted": patents,
        "ipqwery_num_trademark_registered": trademarks,
        
        "openai_api_key": openai_key if openai_key else None,
        
        # Defaults for fields hard to input manually but required/used
        "semrush_global_rank": None, 
        "semrush_bounce_rate": None,
        "semrush_visit_duration": None,
        "semrush_visit_pageviews": None
    }

    print("\nSubmitting data to API...")
    try:
        response = requests.post(API_URL, json=payload)
        if response.status_code == 200:
            data = response.json()
            score = data['sustainability_score']
            components = data['component_scores']
            
            print(f"\n✅ Prediction Success!")
            print(f"🏆 Sustainability Score: {score:.2f} / 100")
            print("-" * 30)
            print(f"USP Score:         {components['usp']:.2f}")
            print(f"GTM Score:         {components['gtm']:.2f}")
            print(f"Pricing Score:     {components['pricing']:.2f}")
            print(f"Tech Score:        {components['tech']:.2f}")
            print("-" * 30)
            
            if 'reasoning' in data and data['reasoning']:
                print(f"\n🤖 AI Reasoning:")
                print(data['reasoning'])
                print("-" * 30)
            
            print(f"Interpretation:")
            if score > 70:
                print("Aggressive Growth / Unicorn Potential")
            elif score > 50:
                print("Healthy Growth / Solid Business")
            else:
                print("Needs Improvement / High Competition")
        else:
            print(f"❌ Error {response.status_code}: {response.text}")

    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to API. Is 'api.py' running in another terminal?")

if __name__ == "__main__":
    main()
