
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("data/ecommerce_reviews_cleaned.csv")

sns.set_theme(style="whitegrid")

# 1. Rating Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Rating", hue="Rating", palette="viridis", legend=False)
plt.title("Distribution of Clothing Review Ratings")
plt.xlabel("Star Rating")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig("figures/01_rating_distribution.png", dpi=300)
plt.close()

# 2. Review Length per Rating
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="Rating", y="Review Length", hue="Rating",
            palette="Set2", legend=False, showfliers=False)
plt.title("Review Length by Star Rating")
plt.xlabel("Star Rating")
plt.ylabel("Review Length (Characters)")
plt.tight_layout()
plt.savefig("figures/02_review_length_by_rating.png", dpi=300)
plt.close()

# 3. Age Distribution
plt.figure(figsize=(9, 5))
sns.histplot(data=df, x="Age", bins=30, kde=True, color="steelblue")
plt.title("Age Distribution of Reviewers")
plt.xlabel("Reviewer Age")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig("figures/03_age_distribution.png", dpi=300)
plt.close()

# 4. Rating Distribution by Department
department_rating = pd.crosstab(
    df["Department Name"],
    df["Rating"],
    normalize="index"
) * 100

department_rating.plot(
    kind="bar",
    stacked=True,
    figsize=(10, 6),
    colormap="viridis"
)

plt.title("Rating Distribution by Department")
plt.xlabel("Department")
plt.ylabel("Percentage of Reviews")
plt.legend(title="Rating", bbox_to_anchor=(1.02, 1))
plt.tight_layout()
plt.savefig("figures/04_ratings_by_department.png", dpi=300)
plt.close()

# Summary statistics
print("\n========== EDA SUMMARY ==========")

print("\nRating counts:")
print(df["Rating"].value_counts().sort_index())

print("\nAge statistics:")
print(df["Age"].describe())

print("\nAverage review length by rating:")
print(df.groupby("Rating")["Review Length"].mean().round(2))

print("\nAverage rating by department:")
print(df.groupby("Department Name")["Rating"].mean().round(2))

print("\nAll 4 EDA graphs saved in figures/ folder!")
