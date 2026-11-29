
import pandas as pd
from sklearn.model_selection import train_test_split

# Load cleaned dataset
df = pd.read_csv("data/ecommerce_reviews_cleaned.csv")

# Target variable
y = df["Rating"]

# First split: 70% training, 30% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Second split: temporary data into 15% validation and 15% test
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["Rating"]
)

# Save separate datasets
train_df.to_csv("data/train.csv", index=False)
val_df.to_csv("data/validation.csv", index=False)
test_df.to_csv("data/test.csv", index=False)

# Show results
print("========== SPLIT RESULTS ==========")

print("\nTraining set:", train_df.shape)
print("Validation set:", val_df.shape)
print("Test set:", test_df.shape)

print("\n========== RATING DISTRIBUTION ==========")

for name, subset in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Test", test_df)
]:
    print(f"\n{name}:")
    print(
        subset["Rating"]
        .value_counts(normalize=True)
        .sort_index()
        .mul(100)
        .round(2)
    )

print("\nTotal records:", len(train_df) + len(val_df) + len(test_df))
print("\nAll three datasets saved successfully!")
