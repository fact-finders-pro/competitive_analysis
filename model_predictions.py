import pandas as pd
import numpy as np
import os
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

def main():
    base_dir = r'C:\Users\polak\Desktop\competitive analysis'
    input_file = os.path.join(base_dir, 'processed_data.csv')
    
    print(f"Reading data from {input_file}...")
    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        print(f"Error: File not found at {input_file}")
        return

    # Filter columns as per the notebook logic
    # Features identified from ml_modefl_competative_analysis.ipynb
    selected_features = [
        'proprietary_tech_score', 
        'gtm_preseed_score', 
        'pricing_preseed_score', 
        'usp_score', 
        'has_website_traffic', 
        'num_funding_rounds', 
        'social_growth_pct', 
        'num_investors', 
        'ipqwery_num_patent_granted', 
        'semrush_global_rank_missing', 
        'semrush_bounce_rate_missing', 
        'semrush_visit_duration_missing', 
        'semrush_visit_pageviews_missing', 
        'max_neighbor_similarity', 
        'semrush_global_rank', 
        'has_ipqwery_num_trademark_registered', 
        'has_ipqwery_num_patent_granted'
    ]
    
    target = "sustainability_score_preseed_mapping"

    # Ensure all features exist in the dataframe
    missing_features = [f for f in selected_features if f not in df.columns]
    if missing_features:
        print(f"Warning: The following features are missing in input data: {missing_features}")
        # Add missing features as 0 or appropriate default if needed for the model to run
        for f in missing_features:
            df[f] = 0 # Simple imputation for missing features not in processed_data.csv (e.g. semrush_global_rank_missing might need calculation)

    # Re-calculate missing flags if they are missing but base columns exist
    if 'semrush_global_rank_missing' in missing_features and 'semrush_global_rank' in df.columns:
        df['semrush_global_rank_missing'] = df['semrush_global_rank'].isna().astype(int)
    
    # Check if target exists
    if target not in df.columns:
        print(f"Error: Target column '{target}' not found in input data.")
        return

    print("Preparing data for training...")
    X = df[selected_features]
    y = df[target]

    # Handle NaNs in X (XGBoost can handle them, but let's be explicit or leave them for XGBoost)
    # The notebook didn't show explicit imputation, relying on XGBoost likely.
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize XGBRegressor with parameters from notebook
    model = XGBRegressor(
        learning_rate=0.05,
        n_estimators=400,
        max_depth=6,
        subsample=0.8,
        random_state=42,
        n_jobs=-1
    )

    print("Training model...")
    model.fit(X_train, y_train)

    # Save model
    models_dir = os.path.join(base_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, 'xgb_model.json')
    print(f"Saving model to {model_path}...")
    model.save_model(model_path) # XGBoost specific save

    print("Evaluating model...")
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Model Performance:")
    print(f"MSE: {mse:.4f}")
    print(f"R2 Score: {r2:.4f}")
    
    # save feature importance
    importance = pd.DataFrame({
        'feature': selected_features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 5 Important Features:")
    print(importance.head(5))

    print("\nModel training workflow validation complete.")

if __name__ == "__main__":
    main()
