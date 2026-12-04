import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv("data/transactions_encoded.csv")

X = df.drop(columns=["transaction_id", "is_anomaly"])
y = df["is_anomaly"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# contamination = proportion attendue d'anomalies, basée sur notre exploration (3%)
model = IsolationForest(n_estimators=200, contamination=0.03, random_state=42)
model.fit(X_train)

# IsolationForest prédit -1 pour anomalie et 1 pour normal : on convertit en 0/1
raw_preds = model.predict(X_test)
y_pred = [1 if p == -1 else 0 for p in raw_preds]

print("Matrice de confusion :")
print(confusion_matrix(y_test, y_pred))

print("Rapport de classification :")
print(classification_report(y_test, y_pred))

joblib.dump(model, "models/isolation_forest.joblib")
print("Modèle sauvegardé dans models/isolation_forest.joblib")