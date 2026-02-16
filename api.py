from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import os
import joblib
from xgboost import XGBRegressor
from typing import List, Optional, Any
import openai

app = FastAPI(title="Competitive Analysis Scoring API")

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# --- Load Artifacts ---
BASE_DIR = r'C:\Users\polak\Desktop\competitive analysis'
MODELS_DIR = os.path.join(BASE_DIR, 'models')

def load_artifact(name):
    path = os.path.join(MODELS_DIR, name)
    if not os.path.exists(path):
        raise RuntimeError(f"Artifact not found: {path}")
    return joblib.load(path)

print("Loading models...")
tfidf_vectorizer = load_artifact('tfidf_vectorizer.joblib')
tfidf_matrix = load_artifact('tfidf_matrix.joblib')
nn_model = load_artifact('nn_model.joblib')
gmm_gtm_data = load_artifact('gmm_gtm_preseed.joblib')
gmm_preseed = gmm_gtm_data['model']
gmm_meta = gmm_gtm_data['meta']

# Load XGBoost model
xgb_model = XGBRegressor()
xgb_model.load_model(os.path.join(MODELS_DIR, 'xgb_model.json'))

# Load Reference Data for ECDFs
ref_semrush_mom = load_artifact('ref_semrush_visits_mom_pct.joblib')
ref_social_growth = load_artifact('ref_social_growth_pct.joblib')
ref_eev = load_artifact('ref_eev_pct.joblib')
ref_semrush_visits = load_artifact('ref_semrush_visits_latest_month.joblib')
ref_org_sim = load_artifact('ref_num_org_similarities.joblib')

print("Models loaded successfully.")

# --- Helper Functions (Replicated from score_calculations.py) ---

def ecdf_scale_single(value, reference_array):
    if pd.isna(value) or reference_array is None:
        return np.nan
    ref = np.sort(reference_array)
    # searchsorted returns index where value would be inserted to maintain order
    rank = np.searchsorted(ref, value, side='right')
    return rank / len(ref)

def _knee_point(sim_vals, min_k=5):
    sim_vals = np.asarray(sim_vals, dtype=float)
    m = sim_vals.size
    if m < min_k: return m - 1
    
    x = np.linspace(0.0, 1.0, m)
    y = (sim_vals - sim_vals.min()) / (sim_vals.max() - sim_vals.min() + 1e-12)

    x1, y1 = x[0], y[0]
    x2, y2 = x[-1], y[-1]
    line_vec = np.array([x2 - x1, y2 - y1])
    line_len = np.linalg.norm(line_vec) + 1e-12

    pts = np.stack([x - x1, y - y1], axis=1)
    cross = np.abs(pts[:, 0] * line_vec[1] - pts[:, 1] * line_vec[0])
    dist_to_line = cross / line_len

    knee_idx = int(np.argmax(dist_to_line))
    return max(knee_idx, min_k - 1)

def compute_usp_single(text_blob, vectorizer, nn_model, tfidf_matrix, min_k=5):
    # Vectorize single text
    vec = vectorizer.transform([text_blob])
    
    # Find neighbors (including potentially itself if in training set, but here we treat as new query against training set)
    # If query is new, k neighbors are from training set.
    # Note: Logic in training included "self" in the partial fit, but here we query against the fixed training matrix.
    # So idx 0 is NOT self, it's the closest neighbor.
    
    distances, indices = nn_model.kneighbors(vec)
    similarities = 1 - distances[0] # 1D array
    
    # In training logic: "sim_row includes self at position 0". 
    # Here: 0 is closest neighbor. We need to prepend a "1.0" (self similarity) to match the logic shape expected by auto_k
    # OR adjust auto_k to not expect self.
    # To match training logic exactly:
    sim_row = np.concatenate(([1.0], similarities))
    # indices generally don't matter for the *score* calculation, only for identifying competitors.
    # We can mock the index row or just use the indices returned
    fake_self_index = -1
    idx_row = np.concatenate(([fake_self_index], indices[0]))
    
    # Now call the logic
    # auto_k_and_threshold expects self at 0 and removes it.
    
    # reusing logic logic
    sim_others = sim_row[1:] # this is just similarities
    # idx_others = idx_row[1:]
    
    # Sort descending
    sim_sorted = np.sort(sim_others)[::-1]
    
    if sim_sorted.size == 0:
        return 0, 0, 0, 0 # usp, k, comp_count, max_sim
        
    knee_idx = _knee_point(sim_sorted, min_k=min_k)
    k_i = int(knee_idx + 1)
    threshold_i = float(sim_sorted[knee_idx])
    
    comp_mask = sim_sorted[:k_i] >= threshold_i
    competitor_count = int(comp_mask.sum())
    max_comp_sim = float(sim_sorted[0]) if sim_sorted.size else 0.0
    
    closeness_penalty = max_comp_sim * 75.0
    density_penalty = min(competitor_count, 20) * 1.5
    usp = 100.0 - (closeness_penalty + density_penalty)
    usp = float(np.clip(usp, 0.0, 100.0))
    
    return usp, max_comp_sim

def preseed_score_calc(web_s, soc_s, w_web=0.6, w_soc=0.4):
    parts, weights = [], []
    if not pd.isna(web_s): parts.append(web_s); weights.append(w_web)
    if not pd.isna(soc_s): parts.append(soc_s); weights.append(w_soc)
    if not parts: return 0.0
    w = np.array(weights, dtype=float)
    w = w / w.sum()
    return float(np.dot(w, np.array(parts, dtype=float)))

def compute_eev_single(data):
    w_prev = data.get("waitlist_prev", 0)
    w_cur = data.get("waitlist_cur", 0)
    b_prev = data.get("beta_prev", 0)
    b_cur = data.get("beta_cur", 0)
    visitors = data.get("website_visitors", 0) # mapped from semrush_visits_latest_month
    
    if pd.isna(visitors) or visitors <= 0:
        return np.nan
        
    delta_waitlist = max(float(w_cur) - float(w_prev), 0.0)
    delta_beta = max(float(b_cur) - float(b_prev), 0.0)
    return ((delta_waitlist + delta_beta) / float(visitors)) * 100.0

def score_prop_tech_single(patent_granted, trademark_registered):
    if pd.isna(patent_granted): patent_granted = 0
    if pd.isna(trademark_registered): trademark_registered = 0
    patent_score = min(patent_granted / 2, 1)
    trademark_score = min(trademark_registered / 5, 1)
    return (0.7 * patent_score + 0.3 * trademark_score) * 100

# --- Pydantic Models ---

class CompanyInput(BaseModel):
    name: str
    short_description: Optional[str] = ""
    description: Optional[str] = ""
    categories: Optional[str] = ""
    
    # GTM/Social
    semrush_visits_latest_month: Optional[float] = None
    semrush_visits_mom_pct: Optional[float] = None
    social_growth_pct: Optional[float] = None
    
    # EEV related
    waitlist_prev: Optional[float] = 0
    waitlist_cur: Optional[float] = 0
    beta_prev: Optional[float] = 0
    beta_cur: Optional[float] = 0
    
    # Pricing/Company Stats
    has_website_traffic: Optional[int] = 1 # 1 or 0
    num_funding_rounds: Optional[float] = 0
    num_investors: Optional[float] = 0
    num_employees_enum: Optional[str] = "11-50"
    num_org_similarities: Optional[float] = 0 # This might be hard to get for single input w/o database
    
    # Prop Tech
    ipqwery_num_patent_granted: Optional[float] = 0
    ipqwery_num_trademark_registered: Optional[float] = 0
    
    # Flags required by model features
    semrush_global_rank: Optional[float] = None
    semrush_bounce_rate: Optional[float] = None
    semrush_visit_duration: Optional[float] = None
    semrush_visit_pageviews: Optional[float] = None
    
    # Optional API Key for Reasoning
    openai_api_key: Optional[str] = None

class PredictionOutput(BaseModel):
    sustainability_score: float
    component_scores: dict
    feature_importance_factors: dict
    reasoning: Optional[str] = None

@app.post("/predict", response_model=PredictionOutput)
def predict(company: CompanyInput):
    data = company.dict()
    
    # 1. USP Score
    text_blob = f"{data['name']} {data['short_description']} {data['description']} {data['categories']}".strip()
    usp_score, max_sim = compute_usp_single(text_blob, tfidf_vectorizer, nn_model, tfidf_matrix)
    
    # 2. GTM Score
    # Impute missing if needed (defaults taken from Pydantic or basic logic)
    sem_mom = data['semrush_visits_mom_pct'] if data['semrush_visits_mom_pct'] is not None else 0
    soc_growth = data['social_growth_pct'] if data['social_growth_pct'] is not None else 0
    
    web_mom_scaled = ecdf_scale_single(sem_mom, ref_semrush_mom)
    social_scaled = ecdf_scale_single(soc_growth, ref_social_growth)
    
    gtm_preseed_score = preseed_score_calc(web_mom_scaled, social_scaled) * 100
    
    # 3. Pricing Score
    visits = data['semrush_visits_latest_month'] if data['semrush_visits_latest_month'] is not None else 0
    # map enum to code (simple mapping based on training)
    # "11-50" maps to 2 in generic cat codes if sorted alphabetically "1-10", "11-50", "51-200"? 
    # For safety, let's just assume a middle ground or 0.2 score contribution if unknown.
    # In training: (df["num_employees_enum"].cat.codes / 5)
    # Let's approximate:
    emp_score_part = 0.4 # default
    
    num_org_sim = data['num_org_similarities'] if data['num_org_similarities'] is not None else 0
    
    # Quantiles from training logic need to be known or computed from ref
    # ref_semrush_visits, ref_org_sim
    q95_visits = np.quantile(ref_semrush_visits, 0.95) if len(ref_semrush_visits) > 0 else 1
    q95_org_sim = np.quantile(ref_org_sim, 0.95) if len(ref_org_sim) > 0 else 1
    
    pricing_score_val = (
        0.25 * (min(max(data['has_website_traffic'], 0), 1)) +
        0.15 * (min(np.log1p(visits) / np.log1p(q95_visits), 1)) +
        0.10 * (min((sem_mom + 100) / 400, 1)) +
        0.15 * (min(data['num_funding_rounds'] / 3, 1)) +
        0.10 * (min(data['num_investors'] / 10, 1)) +
        0.10 * emp_score_part + 
        0.15 * (min(1 - (num_org_sim / q95_org_sim), 1))
    )
    pricing_preseed_score = round(pricing_score_val * 100, 1)
    
    # 4. Prop Tech Score
    prop_tech_score = score_prop_tech_single(data['ipqwery_num_patent_granted'], data['ipqwery_num_trademark_registered'])
    
    # --- Assemble Features for Model ---
    # Must match training feature list order/names
    # ['proprietary_tech_score', 'gtm_preseed_score', 'pricing_preseed_score', 'usp_score', 'has_website_traffic', 'num_funding_rounds', 'social_growth_pct', 'num_investors', 'ipqwery_num_patent_granted', 'semrush_global_rank_missing', 'semrush_bounce_rate_missing', 'semrush_visit_duration_missing', 'semrush_visit_pageviews_missing', 'max_neighbor_similarity', 'semrush_global_rank', 'has_ipqwery_num_trademark_registered', 'has_ipqwery_num_patent_granted']
    
    # Prepare flags
    semrush_global_rank_missing = 1 if data['semrush_global_rank'] is None else 0
    semrush_bounce_rate_missing = 1 if data['semrush_bounce_rate'] is None else 0
    semrush_visit_duration_missing = 1 if data['semrush_visit_duration'] is None else 0
    semrush_visit_pageviews_missing = 1 if data['semrush_visit_pageviews'] is None else 0
    
    semrush_global_rank = data['semrush_global_rank'] if data['semrush_global_rank'] is not None else 0
    has_ip_tm = 1 if data['ipqwery_num_trademark_registered'] > 0 else 0
    has_ip_pat = 1 if data['ipqwery_num_patent_granted'] > 0 else 0
    
    feature_dict = {
        'proprietary_tech_score': [prop_tech_score],
        'gtm_preseed_score': [gtm_preseed_score],
        'pricing_preseed_score': [pricing_preseed_score],
        'usp_score': [usp_score],
        'has_website_traffic': [data['has_website_traffic']],
        'num_funding_rounds': [data['num_funding_rounds']],
        'social_growth_pct': [soc_growth],
        'num_investors': [data['num_investors']],
        'ipqwery_num_patent_granted': [data['ipqwery_num_patent_granted']],
        'semrush_global_rank_missing': [semrush_global_rank_missing],
        'semrush_bounce_rate_missing': [semrush_bounce_rate_missing],
        'semrush_visit_duration_missing': [semrush_visit_duration_missing],
        'semrush_visit_pageviews_missing': [semrush_visit_pageviews_missing],
        'max_neighbor_similarity': [max_sim],
        'semrush_global_rank': [semrush_global_rank],
        'has_ipqwery_num_trademark_registered': [has_ip_tm],
        'has_ipqwery_num_patent_granted': [has_ip_pat]
    }
    
    X_input = pd.DataFrame(feature_dict)
    
    # Predict
    prediction = xgb_model.predict(X_input)[0]
    
    result = {
        "sustainability_score": float(prediction),
        "component_scores": {
            "usp": usp_score,
            "gtm": gtm_preseed_score,
            "pricing": pricing_preseed_score,
            "tech": prop_tech_score
        },
        "feature_importance_factors": {
            "max_sim": max_sim,
             # Add other interesting debug info if needed
        }
    }

    # Generate Reasoning if Key Provided
    if company.openai_api_key:
        try:
            client = openai.OpenAI(api_key=company.openai_api_key)
            
            prompt = intermediate_reasoning_prompt(data, prediction, usp_score, gtm_preseed_score, pricing_preseed_score, prop_tech_score)
            
            completion = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a seasoned Venture Capital Analyst. Analyze the startup scores provided and give a short, punchy assessment (3-4 sentences total) explaining the strengths and weaknesses."},
                    {"role": "user", "content": prompt}
                ]
            )
            result["reasoning"] = completion.choices[0].message.content
        except Exception as e:
            result["reasoning"] = f"Error generating reasoning: {str(e)}"
    
    return result

def intermediate_reasoning_prompt(data, score, usp, gtm, pricing, tech):
    return (
        f"Startup: {data['name']}\n"
        f"Description: {data['short_description']}\n"
        f"Overall Sustainability Score: {score:.1f}/100\n"
        f"Component Scores:\n"
        f"- USP (Uniqueness): {usp:.1f}/100\n"
        f"- GTM (Growth/Traction): {gtm:.1f}/100\n"
        f"- Pricing/Team/Finance: {pricing:.1f}/100\n"
        f"- Tech/IP: {tech:.1f}/100\n\n"
        f"Provide a brief analysis of why this score is what it is, highlighting the main driver (positive or negative)."
    )

if __name__ == "__main__":
    import uvicorn
    # Use reload=True for development, but ensure it works with the current script
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)