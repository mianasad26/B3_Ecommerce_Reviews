
import pandas as pd

# Load original dataset
df = pd.read_csv("data/Womens Clothing E-Commerce Reviews.csv")

print("Original shape:", df.shape)

# Remove unnecessary index column
df = df.drop(columns=["Unnamed: 0"])

# Drop rows where Review Text is empty
df = df.dropna(subset=["Review Text"])

# Remove rows containing only spaces
df["Review Text"] = df["Review Text"].astype(str).str.strip()
df = df[df["Review Text"] != ""]

# Fill missing titles with empty text
df["Title"] = df["Title"].fillna("")

# Merge title and review text
df["Full Review"] = (
    df["Title"].str.strip() + " " +
    df["Review Text"].str.strip()
).str.strip()

# Fill missing product categories
category_cols = [
    "Division Name",
    "Department Name",
    "Class Name"
]

df[category_cols] = df[category_cols].fillna("Unknown")

# Create review length feature
df["Review Length"] = df["Full Review"].str.len()

# Save cleaned dataset
df.to_csv("data/ecommerce_reviews_cleaned.csv", index=False)

print("\n========== CLEANING RESULTS ==========")
print("Cleaned shape:", df.shape)
print("Remaining missing values:")
print(df.isnull().sum())

print("\nRating distribution:")
print(df["Rating"].value_counts().sort_index())

print("\nFirst 5 merged reviews:")
print(df["Full Review"].head())

print("\nCleaned dataset saved successfully!")
