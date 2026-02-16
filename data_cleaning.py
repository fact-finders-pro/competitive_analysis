import pandas as pd
import numpy as np
import os

def clean_data():
    # Define paths
    base_dir = r'C:\Users\polak\Desktop\competitive analysis'
    input_file = os.path.join(base_dir, 'final_data.csv')
    output_file = os.path.join(base_dir, 'cleaned_data.csv')

    print(f"Reading data from {input_file}...")
    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        print(f"Error: File not found at {input_file}")
        return

    print(f"Initial shape: {df.shape}")

    # Columns to keep/ensure exist
    # Based on competative_analysis_score_calculations.ipynb requirements:
    # name, short_description, description, categories
    
    # Check for missing values in critical text columns and fill them
    text_columns = ['name', 'short_description', 'description', 'categories']
    
    for col in text_columns:
        if col in df.columns:
            print(f"Filling NaNs in {col}...")
            df[col] = df[col].fillna("")
        else:
            print(f"Warning: Column {col} not found in input data! Creating it as empty strings.")
            df[col] = ""

    # Additional cleaning can be added here if needed
    # For now, just ensuring text fields are strings is critical for the scoring algorithm

    print(f"Saving cleaned data to {output_file}...")
    df.to_csv(output_file, index=False)
    print("Data cleaning complete.")

if __name__ == "__main__":
    clean_data()
