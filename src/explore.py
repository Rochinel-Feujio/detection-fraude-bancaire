import pandas as pd

df = pd.read_csv("data/transactions.csv")

print("1. Shape (lignes, colonnes) :")
print(df.shape)

print("2. Types de colonnes :")
print(df.dtypes)

print("3. Valeurs manquantes par colonne :")
print(df.isnull().sum())

print("4. Lignes dupliquées :")
print(df.duplicated().sum())

print("5. transaction_id dupliqués :")
print(df["transaction_id"].duplicated().sum())

print("6. Valeurs uniques de merchant_category :")
print(df["merchant_category"].unique())
print("Nombre de catégories :")
print(df["merchant_category"].nunique())

print("7. Statistiques sur amount :")
print(df["amount"].describe())

print("8. Nombre d'anomalies :")
print(df["is_anomaly"].sum())
print("Pourcentage d'anomalies :")
print(df["is_anomaly"].mean() * 100)
