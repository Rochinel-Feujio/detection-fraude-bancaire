import pandas as pd

df = pd.read_csv("data/transactions.csv")

df_encoded = pd.get_dummies(df, columns=["merchant_category"])

print("Colonnes avant encodage :")
print(df.columns.tolist())

print("Colonnes après encodage :")
print(df_encoded.columns.tolist())

print("Aperçu des 5 premières lignes encodées :")
print(df_encoded.head())

df_encoded.to_csv("data/transactions_encoded.csv", index=False)
print("Fichier encodé sauvegardé dans data/transactions_encoded.csv")
