import pandas as pd
import numpy as np
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.mixture import GaussianMixture

def ecdf_scale(series: pd.Series, reference_series=None) -> pd.Series:
    """
    Maps values to [0,1] based on empirical CDF (rank percentile).
    If reference_series is provided, it uses that for ranking (inference mode).
    Robust to outliers; no need to set min/max.
    NaNs stay NaN.
    """
    s = series.astype(float)
    mask = s.notna()
    out = pd.Series(np.nan, index=s.index, dtype=float)
    if mask.sum() == 0:
        return out
    
    if reference_series is not None:
         # Inference mode: rank s against reference
         ref = reference_series.dropna().sort_values()
         # searchsorted returns insertion index i where ref[i-1] < v <= ref[i]
         # we normalize by len(ref)
         ranks = ref.searchsorted(s[mask], side='right') / len(ref)
         out.loc[mask] = ranks
    else:
        # Training mode: rank within itself
        ranks = s[mask].rank(method="average", pct=True)  # (0,1]
        out.loc[mask] = ranks.values
    return out

def fit_3class_gmm(scores: pd.Series, random_state=42):
    """
    Fit a 3-component GMM on 1D scores (0..1), ignoring NaNs.
    Returns the fitted GMM and metadata.
    """
    x = scores.dropna().values.reshape(-1, 1)
    if len(x) < 30:
        # too few points: fallback to quantiles
        q1, q2 = scores.quantile([0.33, 0.66])
        return None, {"method": "quantile_fallback", "q1": float(q1), "q2": float(q2)}

    gmm = GaussianMixture(n_components=3, random_state=random_state)
    gmm.fit(x)

    # Determine which component corresponds to weak/moderate/strong by component mean
    comp_means = gmm.means_.flatten()
    order = np.argsort(comp_means)  # low -> high

    meta = {
        "method": "gmm",
        "component_means": comp_means.tolist(),
        "weak_component": int(order[0]),
        "moderate_component": int(order[1]),
        "strong_component": int(order[2]),
    }
    return gmm, meta

def assign_gmm_label(score, gmm, meta):
    if pd.isna(score):
        return "Insufficient Data"
    
    if meta["method"] == "quantile_fallback":
        if score < meta["q1"]: return "Weak GTM"
        if score < meta["q2"]: return "Moderate GTM"
        return "Strong GTM"
    
    if gmm:
        comp = int(gmm.predict(np.array([[float(score)]]))[0])
        if comp == meta["weak_component"]:
            return "Weak GTM"
        elif comp == meta["moderate_component"]:
            return "Moderate GTM"
        else:
            return "Strong GTM"
    return "Insufficient Data"

def _knee_point(sim_vals, min_k=5):
    """
    sim_vals: 1D array of similarities excluding self, sorted descending.
    Returns knee index (0-based) in sim_vals.
    """
    sim_vals = np.asarray(sim_vals, dtype=float)
    m = sim_vals.size
    if m < min_k:
        return m - 1
    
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
    knee_idx = max(knee_idx, min_k - 1)
    return knee_idx

def auto_k_and_threshold(sim_row, idx_row, min_k=5):
    # exclude self (assumes first is self)
    sim_others = sim_row[1:]
    idx_others = idx_row[1:]

    order = np.argsort(-sim_others)
    sim_sorted = sim_others[order]
    idx_sorted = idx_others[order]

    if sim_sorted.size == 0:
        return 0, 0.0, 0, 0.0, np.array([], dtype=int)

    knee_idx = _knee_point(sim_sorted, min_k=min_k)

    k_i = int(knee_idx + 1)
    threshold_i = float(sim_sorted[knee_idx])

    comp_mask = sim_sorted[:k_i] >= threshold_i
    competitor_ids = idx_sorted[:k_i][comp_mask]
    competitor_count = int(comp_mask.sum())
    max_comp_sim = float(sim_sorted[0]) if sim_sorted.size else 0.0

    return k_i, threshold_i, competitor_count, max_comp_sim, competitor_ids

def compute_usp_auto(sim_row, idx_row, min_k=5):
    k_i, thr_i, comp_count, max_sim, comp_ids = auto_k_and_threshold(sim_row, idx_row, min_k=min_k)

    closeness_penalty = max_sim * 75.0
    density_penalty = min(comp_count, 20) * 1.5
    usp = 100.0 - (closeness_penalty + density_penalty)
    usp = float(np.clip(usp, 0.0, 100.0))

    if usp <= 5:
        status = "No uniqueness found"
    elif comp_count == 0:
        status = "Strong differentiation"
    else:
        status = "Moderate differentiation"

    return usp, status, k_i, thr_i, comp_count, max_sim

def preseed_score_row(web_s, soc_s, w_web=0.6, w_soc=0.4):
    parts, weights = [], []
    if not pd.isna(web_s):
        parts.append(web_s); weights.append(w_web)
    if not pd.isna(soc_s):
        parts.append(soc_s); weights.append(w_soc)
    if not parts:
        return np.nan
    w = np.array(weights, dtype=float)
    w = w / w.sum()
    return float(np.dot(w, np.array(parts, dtype=float)))

def compute_eev(row):
    w_prev, w_cur = row.get("waitlist_prev", 0), row.get("waitlist_cur", 0)
    b_prev, b_cur = row.get("beta_prev", 0), row.get("beta_cur", 0)
    visitors = row.get("website_visitors", 0)

    if pd.isna(visitors) or visitors <= 0:
        return np.nan

    delta_waitlist = max(float(w_cur) - float(w_prev), 0.0)
    delta_beta = max(float(b_cur) - float(b_prev), 0.0)
    eev = ((delta_waitlist + delta_beta) / float(visitors)) * 100.0
    return eev

def score_proprietary_tech(patent_granted, trademark_registered):
    if pd.isna(patent_granted): patent_granted = 0
    if pd.isna(trademark_registered): trademark_registered = 0

    patent_score = min(patent_granted / 2, 1)
    trademark_score = min(trademark_registered / 5, 1)

    ip_score = 0.7 * patent_score + 0.3 * trademark_score
    final_score = ip_score

    if final_score >= 0.5:
        signal = "Positive"
    else:
        signal = "Neutral"

    return {
        "patent_count": patent_granted,
        "trademark_count": trademark_registered,
        "ip_protection_score": round(ip_score, 3),
        "proprietary_tech_score": round(final_score, 3),
        "proprietary_tech_signal": signal
    }

def main():
    base_dir = r'C:\Users\polak\Desktop\competitive analysis'
    models_dir = os.path.join(base_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    input_file = os.path.join(base_dir, 'cleaned_data.csv')
    output_file = os.path.join(base_dir, 'processed_data.csv')
    
    print(f"Reading data from {input_file}...")
    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        print(f"Error: File not found at {input_file}")
        return

    # --- USP Score ---
    print("Calculating USP Scores...")
    df["text_blob"] = (
        df["name"].fillna("") + " " +
        df["short_description"].fillna("") + " " +
        df["description"].fillna("") + " " +
        df["categories"].fillna("")
    ).str.strip()

    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X = vectorizer.fit_transform(df["text_blob"])
    
    # Save Vectorizer
    joblib.dump(vectorizer, os.path.join(models_dir, 'tfidf_vectorizer.joblib'))
    # Save Matrix X for NearestNeighbors search during inference
    joblib.dump(X, os.path.join(models_dir, 'tfidf_matrix.joblib'))
    joblib.dump(df['name'].tolist(), os.path.join(models_dir, 'company_names.joblib'))

    n_for_nn = X.shape[0]
    k_max = min(200, n_for_nn)

    nn = NearestNeighbors(n_neighbors=k_max, metric="cosine", algorithm="brute")
    nn.fit(X)
    joblib.dump(nn, os.path.join(models_dir, 'nn_model.joblib'))

    distances, indices = nn.kneighbors(X)
    similarities = 1 - distances

    n = similarities.shape[0]
    usp_scores, usp_status, max_sims = [], [], []

    for i in range(n):
        usp, status, k_i, thr_i, c, ms = compute_usp_auto(similarities[i], indices[i], min_k=5)
        usp_scores.append(round(usp, 2))
        usp_status.append(status)
        max_sims.append(round(ms, 4))

    df["usp_score"] = usp_scores
    df["usp_status"] = usp_status
    df["max_neighbor_similarity"] = max_sims
    
    # Save top competitors list for reference if needed, but not strictly required for API score logic

    # --- GTM Score ---
    print("Calculating GTM Scores...")
    np.random.seed(42)
    # Mock/Impute
    if "social_growth_pct" not in df.columns:
        df["social_growth_pct"] = np.random.normal(loc=5, scale=3, size=len(df))
    if "semrush_visits_mom_pct" not in df.columns:
         df["semrush_visits_mom_pct"] = np.random.normal(loc=0, scale=10, size=len(df))
    
    # Save reference distributions for ECDF
    joblib.dump(df["semrush_visits_mom_pct"].values, os.path.join(models_dir, 'ref_semrush_visits_mom_pct.joblib'))
    joblib.dump(df["social_growth_pct"].values, os.path.join(models_dir, 'ref_social_growth_pct.joblib'))

    df["web_mom_scaled"] = ecdf_scale(df["semrush_visits_mom_pct"])
    df["social_scaled"]  = ecdf_scale(df["social_growth_pct"])

    df["gtm_preseed_score"] = df.apply(
        lambda r: preseed_score_row(r["web_mom_scaled"], r["social_scaled"]),
        axis=1
    ) * 100

    gmm_preseed, meta_preseed = fit_3class_gmm(df["gtm_preseed_score"])
    joblib.dump({'model': gmm_preseed, 'meta': meta_preseed}, os.path.join(models_dir, 'gmm_gtm_preseed.joblib'))
    
    df["gtm_preseed_signal"] = df["gtm_preseed_score"].apply(lambda s: assign_gmm_label(s, gmm_preseed, meta_preseed))
    
    # Optional: GTM Seed Score (EEV) logic
    # Just mocking the columns to ensure no errors if they are missing
    for c in ["waitlist_prev", "waitlist_cur", "beta_prev", "beta_cur", "semrush_visits_latest_month"]:
        if c not in df.columns:
            df[c] = np.random.randint(10, 1000, size=len(df))
    
    df["website_visitors"] = df["semrush_visits_latest_month"].astype(float)
    df["eev_pct"] = df.apply(compute_eev, axis=1)
    
    joblib.dump(df["eev_pct"].values, os.path.join(models_dir, 'ref_eev_pct.joblib'))
    df["eev_scaled"] = ecdf_scale(df["eev_pct"])
    df["gtm_seed_score"] = df["eev_scaled"]
    
    # --- Pricing Score ---
    print("Calculating Pricing Scores...")
    # Mock missing columns
    cols_check = ["has_website_traffic", "num_funding_rounds", "num_investors", "num_org_similarities"]
    for col in cols_check:
        if col not in df.columns:
             df[col] = np.random.randint(1, 10, size=len(df)) if col != "has_website_traffic" else 1

    if "num_employees_enum" not in df.columns:
        df["num_employees_enum"] = "11-50"
    if df["num_employees_enum"].dtype == 'object':
         df["num_employees_enum"] = df["num_employees_enum"].astype("category")

    # Save reference distributions for Pricing
    joblib.dump(df["semrush_visits_latest_month"].values, os.path.join(models_dir, 'ref_semrush_visits_latest_month.joblib'))
    joblib.dump(df["num_org_similarities"].values, os.path.join(models_dir, 'ref_num_org_similarities.joblib'))

    pricing_preseed_score = (
        0.25 * (df["has_website_traffic"].clip(0, 1)) +
        0.15 * (
            (np.log1p(df["semrush_visits_latest_month"]) /
             np.log1p(df["semrush_visits_latest_month"].quantile(0.95)))
            .clip(0, 1)
        ) +
        0.10 * (
            ((df["semrush_visits_mom_pct"] + 100) / 400).clip(0, 1)
        ) +
        0.15 * (df["num_funding_rounds"] / 3).clip(0, 1) +
        0.10 * (df["num_investors"] / 10).clip(0, 1) +
        0.10 * (df["num_employees_enum"].cat.codes / 5).clip(0, 1) +
        0.15 * (1 - (df["num_org_similarities"] /
                     df["num_org_similarities"].quantile(0.95))).clip(0, 1)
    )
    df["pricing_preseed_score"] = (pricing_preseed_score.clip(0, 1) * 100).round(1)

    # --- Proprietary Tech Score ---
    print("Calculating Proprietary Tech Scores...")
    if "ipqwery_num_patent_granted" not in df.columns: df["ipqwery_num_patent_granted"] = 0
    if "ipqwery_num_trademark_registered" not in df.columns: df["ipqwery_num_trademark_registered"] = 0

    prop_tech = df.apply(lambda r: score_proprietary_tech(r['ipqwery_num_patent_granted'], r['ipqwery_num_trademark_registered']), axis=1)
    df['proprietary_tech_score'] = prop_tech.apply(lambda x: x['proprietary_tech_score'] * 100).round(1)

    # --- Final Score ---
    print("Calculating Final Competitive Score...")
    df["sustainability_score_preseed_mapping"] = (
        0.45 * df["usp_score"] +
        0.20 * df["gtm_preseed_score"] +
        0.15 * df["pricing_preseed_score"] +
        0.20 * df["proprietary_tech_score"]
    )
    df.sort_values(by="sustainability_score_preseed_mapping", ascending=False, inplace=True)

    print(f"Saving processed data to {output_file}...")
    df.to_csv(output_file, index=False)
    print("Scoring calculations complete. Artifacts saved to 'models/'")

if __name__ == "__main__":
    main()
