import matplotlib.pyplot as plt
import seaborn as sns
# Import required library
import pandas as pd
from sklearn.datasets import load_iris

# Load Iris dataset
iris = load_iris(as_frame=True)

# Convert dataset into DataFrame
df = iris.frame

# Display first five rows
print("First Five Rows:")
print(df.head())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns)

# Dataset ki complete information
print("\nDataset Information:")
df.info()

# Statistical Summary
print("\nStatistical Summary:")
print(df.describe())

# Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Check Duplicate Records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Check Target Distribution
print("\nTarget Distribution:")
print(df["target"].value_counts())

# Display Flower Species Names
print("\nFlower Species:")
print(iris.target_names)

# Convert Target Numbers into Species Names
df["species"] = df["target"].map(
    dict(enumerate(iris.target_names))
)

print("\nUpdated Dataset:")
print(df.head())
# Graph 1: Species Count Plot

plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="species")

plt.title("Number of Flowers in Each Species")
plt.xlabel("Flower Species")
plt.ylabel("Number of Flowers")

plt.tight_layout()
plt.savefig("visualizations/species_count.png")
plt.show()
# Graph 2: Pair Plot

sns.pairplot(
    df,
    hue="species",
    vars=[
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)"
    ]
)

plt.savefig("visualizations/feature_relationship.png")
plt.show()
# Graph 3: Petal Length Box Plot

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="species",
    y="petal length (cm)"
)

plt.title("Petal Length Distribution by Species")
plt.xlabel("Flower Species")
plt.ylabel("Petal Length (cm)")

plt.tight_layout()
plt.savefig("visualizations/petal_boxplot.png")
plt.show()
# Save Dataset

df.to_csv("data/iris.csv", index=False)

print("\nDataset saved successfully!")