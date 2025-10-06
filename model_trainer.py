# model_trainer.py

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest
import joblib
import numpy as np

print("Starting model training...")

# --- 1. Transaction Categorization Model ---

# Create a sample dataset
data = {
    'description': [
        'STARBUCKS COFFEE', 'AMAZON PRIME', 'UBER TRIP', 'WHOLE FOODS MARKET',
        'NETFLIX.COM', 'SHELL GAS STATION', 'GROCERY STORE 123', 'LYFT RIDE',
        'ONLINE SHOPPING MART', 'MONTHLY RENT', 'ELECTRICITY BILL'
    ],
    'category': [
        'Food & Drink', 'Shopping', 'Transport', 'Groceries',
        'Bills & Utilities', 'Transport', 'Groceries', 'Transport',
        'Shopping', 'Housing', 'Bills & Utilities'
    ]
}
df_cat = pd.DataFrame(data)

# Create a text classification pipeline
category_model = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', MultinomialNB())
])

# Train the model
category_model.fit(df_cat['description'], df_cat['category'])

# Save the trained model
joblib.dump(category_model, 'category_model.joblib')
print("✅ Transaction categorization model trained and saved as 'category_model.joblib'")


# --- 2. Fraud Detection Model ---

# Create a sample dataset for fraud detection
# Normal transactions
np.random.seed(42)
data_fraud = {
    'amount': np.random.normal(50, 20, 95).tolist() + [3000, 4500, 10, 5000, 2500], # Add anomalies
    'hour_of_day': np.random.normal(14, 4, 95).tolist() + [2, 3, 23, 1, 4] # Add anomalies
}
df_fraud = pd.DataFrame(data_fraud)
df_fraud = df_fraud[df_fraud['amount'] > 0] # Ensure amounts are positive

# Initialize the Isolation Forest model
# contamination='auto' is a good starting point
fraud_model = IsolationForest(contamination='auto', random_state=42)

# Train the model
fraud_model.fit(df_fraud[['amount', 'hour_of_day']])

# Save the trained model
joblib.dump(fraud_model, 'fraud_model.joblib')
print("✅ Fraud detection model trained and saved as 'fraud_model.joblib'")
print("\nModel training complete!")
