
import pandas as pd
import numpy as np

# 1. Load dataset
df = pd.read_csv("data/train.csv")

# 2. Display dataset dimensions
print("Dataset Shape:", df.shape)

# 3. Display first five records
print("\nFirst Five Records:")
print(df.head())

# 4. Display column information
print("\nDataset Information:")
print(df.info())

# 5. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 6. Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 7. Analyze target variable
print("\nFailure Distribution:")
print(df["failed"].value_counts())

print("\nFailure Percentage:")
print(df["failed"].value_counts(normalize=True) * 100)

# 8. Check numerical statistics
print("\nStatistical Summary:")
print(df.describe())
# 7. Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())


# 8. Analyze target variable
print("\nFailure Distribution:")
print(df["failed"].value_counts())


# 9. Calculate failure percentage
print("\nFailure Percentage:")
print(df["failed"].value_counts(normalize=True) * 100)


# 10. Statistical summary
print("\nStatistical Summary:")
print(df.describe())


# 11. Display all column names
print("\nColumn Names:")
print(df.columns.tolist())