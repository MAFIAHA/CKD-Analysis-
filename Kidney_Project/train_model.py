import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
import pickle

# 1. Load Data
df = pd.read_csv("kidney_disease_train.csv")

# 2. Simplified Feature Selection (Focusing on the 5 keys)
# 0 = notckd (Healthy), 1 = ckd (At Risk)
df['classification'] = df['classification'].apply(lambda x: 0 if 'not' in str(x).lower() else 1)
features = ['age', 'bp', 'sg', 'al', 'hemo']
X = df[features]
y = df['classification']

# 3. Simple Cleaning
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)

# 4. Train 2 Models
models = {
    "Random Forest (Ensemble)": RandomForestClassifier(n_estimators=100, random_state=42).fit(X_imputed, y),
    "Logistic Regression (Statistical)": LogisticRegression().fit(X_imputed, y)
}

# 5. Save
with open("kidney_model.pkl", "wb") as f:
    pickle.dump({"models": models, "features": features}, f)

print("✅ New Simplified Model Created!")