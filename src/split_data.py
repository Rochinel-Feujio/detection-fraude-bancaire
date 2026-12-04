import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/transactions_encoded.csv")

X = df.drop(columns=["transaction_id", "is_anomaly"])
y = df["is_anomaly"]

print("Shape de X :", X.shape)
print("Shape de y :", y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("Taille train :", X_train.shape[0])
print("Taille test :", X_test.shape[0])
print("Pourcentage anomalies dans train :", y_train.mean() * 100)
print("Pourcentage anomalies dans test :", y_test.mean() * 100)