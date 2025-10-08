import pandas as pd
import os
df = pd.read_csv('data/train.csv')
numeric_cols = df.select_dtypes(exclude=['object']).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
cat_cols = df.select_dtypes(include=['object']).columns
df[cat_cols] = df[cat_cols].fillna('missing')
os.makedirs('data', exist_ok=True)
df.to_parquet('data/processed_df.parquet', index=False)
print("✅ processed_df.parquet created successfully in data/ folder")
