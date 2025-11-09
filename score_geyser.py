import pandas as pd
import joblib
import os

# Load model
model = joblib.load('models/linear_regression_pipeline.joblib')  # Adjust filename as needed

# Load geyser dataset
geyser_df = pd.read_csv('data/raw/geyser.tsv', sep=r'\s+')  # Adjust path and filename


# Score dataset
geyser_df['predicted_waiting'] = model.predict(geyser_df[['eruptions']])

# Save scored dataset
os.makedirs('data/scored', exist_ok=True)
geyser_df.to_csv('data/scored/geyser_scored.csv', index=False)


