
import pandas as pd

file_path = "data/Womens Clothing E-Commerce Reviews.csv"

df = pd.read_csv(file_path)

print("\n========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== RATING DISTRIBUTION ==========")
print(df["Rating"].value_counts().sort_index())

print("\n========== DUPLICATE ROWS ==========")
print(df.duplicated().sum())
