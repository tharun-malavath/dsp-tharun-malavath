import pandas as pd
import os

# Load raw data
df = pd.read_csv('data/train.csv')

# Fill numeric missing values
numeric_cols = df.select_dtypes(exclude=['object']).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

# Fill categorical missing values
cat_cols = df.select_dtypes(include=['object']).columns
df[cat_cols] = df[cat_cols].fillna('missing')

# Ensure data folder exists
os.makedirs('data', exist_ok=True)

# Save as parquet
df.to_parquet('data/processed_df.parquet', index=False)

print("✅ processed_df.parquet created successfully in data/ folder")
