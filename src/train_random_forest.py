import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv("data/transactions_encoded.csv")

X = df.drop(columns=["transaction_id", "is_anomaly"])
y = df["is_anomaly"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# class_weight="balanced" compense le déséquilibre des classes (3% de fraudes)
model = RandomForestClassifier(
    n_estimators=200, class_weight="balanced", random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Matrice de confusion :")
print(confusion_matrix(y_test, y_pred))

print("Rapport de classification :")
print(classification_report(y_test, y_pred))

joblib.dump(model, "models/random_forest.joblib")
print("Modèle sauvegardé dans models/random_forest.joblib")