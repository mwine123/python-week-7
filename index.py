
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import seaborn as sns

# Load the Iris dataset
iris = load_iris()
iris_df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
iris_df['species'] = iris.target_names[iris.target]

# Display the first few rows
print("First few rows of the Iris dataset:")
print(iris_df.head())

# Check data types and missing values
print("\nData types and missing values:")
print(iris_df.info())
print("\nMissing values count:")
print(iris_df.isnull().sum())

# Since Iris dataset doesn't typically have missing values, let's simulate handling if any
if iris_df.isnull().values.any():
    print("Handling missing values...")
    iris_df = iris_df.dropna()  # Drop rows with missing values
else:
    print("No missing values found.")

# Compute basic statistics of numerical columns
print("Basic statistics of numerical columns:")
print(iris_df.describe())

# Group by species and compute mean of sepal length
print("\nMean sepal length by species:")
print(iris_df.groupby('species')['sepal length (cm)'].mean())

# Line chart (for demonstration, let's plot mean sepal length across species)
species_mean_sepal_length = iris_df.groupby('species')['sepal length (cm)'].mean()
plt.figure(figsize=(8,5))
plt.plot(species_mean_sepal_length.index, species_mean_sepal_length.values, marker='o')
plt.title('Mean Sepal Length Across Species')
plt.xlabel('Species')
plt.ylabel('Mean Sepal Length (cm)')
plt.show()

# Bar chart: Average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x='species', y='petal length (cm)', data=iris_df, ci=None)
plt.title('Average Petal Length by Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.show()

# Histogram: Sepal length distribution
plt.figure(figsize=(8,5))
plt.hist(iris_df['sepal length (cm)'], bins=10, edgecolor='black')
plt.title('Distribution of Sepal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Frequency')
plt.show()

# Scatter plot: Sepal length vs. Petal length
plt.figure(figsize=(8,5))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=iris_df)
plt.title('Sepal Length vs. Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.show()

