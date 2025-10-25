import pandas as pd

df = pd.read_csv("../dataset/tox21/tox21p53_cleaned.csv")
df["smiles_length"] = df["smiles"].apply(len)

print(df["smiles_length"].describe())
