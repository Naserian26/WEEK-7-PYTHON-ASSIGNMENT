# ============================================
# Analyzing Data with Pandas & Visualizing Results with Matplotlib
# ============================================

# Task 1: Load and Explore the Dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load dataset
try:
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to DataFrame
    print("Dataset loaded successfully!\n")
except FileNotFoundError:
    print("Error: Dataset not found.")
except Exception as e:
    print(f"Unexpected error occurred: {e}")

# Inspect first few rows
print("First 5 rows of dataset:")
print(df.head())

# Check structure (data types, missing values)
print("\nDataset Info:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

# Clean dataset (no missing values in Iris, but if present, drop them)
df = df.dropna()

# ============================================
# Task 2: Basic Data Analysis
# ============================================

# Basic statistics
print("\nSummary Statistics:")
print(df.describe())

# Grouping - compute mean of numerical columns by species
print("\nMean values grouped by species (with target numbers):")
print(df.groupby("target").mean())

# Replace target with actual species names for clarity
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

print("\nMean values grouped by species (with names):")
print(df.groupby("species").mean())

# Observations
print("\nObservations:")
print("- Setosa generally has smaller petal lengths and widths compared to other species.")
print("- Virginica tends to have the largest petal dimensions.")
print("- Versicolor falls in between the two.")

# ============================================
# Task 3: Data Visualization
# ============================================

# 1. Line chart (trend across samples)
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.plot(df.index, df["sepal width (cm)"], label="Sepal Width")
plt.title("Line Chart of Sepal Dimensions")
plt.xlabel("Sample Index")
plt.ylabel("Measurement (cm)")
plt.legend()
plt.show()

# 2. Bar chart (average petal length per species)
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None)
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal length)
plt.figure(figsize=(8,5))
plt.hist(df["sepal length (cm)"], bins=15, color="skyblue", edgecolor="black")
plt.title("Histogram of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot (Sepal Length vs Petal Length)
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df)
plt.title("Sepal Length vs Petal Length by Species")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
