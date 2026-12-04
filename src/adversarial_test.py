import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/transactions_encoded.csv")
X = df.drop(columns=["transaction_id", "is_anomaly"])
y = df["is_anomaly"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = joblib.load("models/random_forest.joblib")

# On garde uniquement les vraies fraudes correctement détectées (TP)
y_pred = model.predict(X_test)
fraud_mask = (y_test == 1) & (y_pred == 1)
X_fraud_detected = X_test[fraud_mask].copy()

print("Fraudes correctement détectées avant attaque :", len(X_fraud_detected))

# Attaque par évasion : on réduit le montant de 15 %
X_attacked = X_fraud_detected.copy()
X_attacked["amount"] = X_attacked["amount"] * 0.85

y_pred_attacked = model.predict(X_attacked)
n_evaded = (y_pred_attacked == 0).sum()

print("Fraudes qui échappent au modèle après perturbation :", n_evaded)
print("Taux d'évasion :", round(n_evaded / len(X_fraud_detected) * 100, 1), "%")