import pandas as pd

df = pd.read_csv("dataset/isl_landmarks.csv")

print("Total samples:", len(df))
print("\nSamples per sign:")
print(df["label"].value_counts())

print("\nHand count:")
print(df.groupby("label")["num_hands"].value_counts())

print("\nMissing values:", df.isnull().sum().sum())
print("\nDataset shape:", df.shape)