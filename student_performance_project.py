import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo

# Student Performance dataset from UCI (ID: 320)
student = fetch_ucirepo(id=320)

# Combine input features and target columns
X = student.data.features
Y = student.data.targets
parts = [part for part in (X, Y) if part is not None]
df = pd.concat(parts, axis=1)

print("ORIGINAL DATASET")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nDataset information:")
df.info()

# Data cleaning
print("\nMissing values before cleaning:")
print(df.isnull().sum())

print("\nDuplicate rows before cleaning:", df.duplicated().sum())

df.columns = df.columns.astype(str).str.strip()
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

df = df.drop_duplicates()
df = df.dropna().reset_index(drop=True)

print("\nCLEANED DATASET")
print(df.head())
print("\nMissing values after cleaning:")
print(df.isnull().sum())
print("\nDuplicate rows after cleaning:", df.duplicated().sum())
print("\nFinal dataset shape:", df.shape)

# Save cleaned data in the same folder as this Python file
df.to_csv("cleaned_student_dataset.csv", index=False)
print("\nCleaned dataset saved as cleaned_student_dataset.csv")

# Visualization
sns.set_theme(style="whitegrid")

# Find columns safely, without assuming every dataset version has all columns
column_lookup = {str(col).lower(): col for col in df.columns}
def get_col(name):
    return column_lookup.get(name.lower())

# 1. Final grade distribution
final_grade = get_col("G3")
if final_grade:
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x=final_grade, bins=10, kde=True)
    plt.title("Final Grade (G3) Distribution")
    plt.xlabel("Final Grade")
    plt.ylabel("Number of Students")
    plt.tight_layout()
    plt.show()
else:
    print("G3 column not found. Skipping final-grade graph.")

# 2. Gender distribution
sex = get_col("sex")
if sex:
    plt.figure(figsize=(6, 5))
    sns.countplot(data=df, x=sex)
    plt.title("Gender Distribution")
    plt.xlabel("Gender")
    plt.ylabel("Number of Students")
    plt.tight_layout()
    plt.show()
else:
    print("sex column not found. Skipping gender graph.")

# 3. Study time distribution
studytime = get_col("studytime")
if studytime:
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x=studytime)
    plt.title("Weekly Study Time")
    plt.xlabel("Study Time Category")
    plt.ylabel("Number of Students")
    plt.tight_layout()
    plt.show()
else:
    print("studytime column not found. Skipping study-time graph.")

# 4. Absences versus final grade
absences = get_col("absences")
if absences and final_grade:
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x=absences, y=final_grade)
    plt.title("Absences vs Final Grade")
    plt.xlabel("Absences")
    plt.ylabel("Final Grade")
    plt.tight_layout()
    plt.show()
else:
    print("absences or G3 column not found. Skipping absences graph.")

# 5. Previous grade versus final grade
previous_grade = get_col("G2")
if previous_grade and final_grade:
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x=previous_grade, y=final_grade)
    plt.title("Previous Grade (G2) vs Final Grade (G3)")
    plt.xlabel("Previous Grade (G2)")
    plt.ylabel("Final Grade (G3)")
    plt.tight_layout()
    plt.show()
else:
    print("G2 or G3 column not found. Skipping grade comparison graph.")

# 6. Correlation heatmap for numerical columns
numeric_df = df.select_dtypes(include="number")
if not numeric_df.empty:
    plt.figure(figsize=(12, 8))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()
else:
    print("No numerical columns found. Skipping correlation heatmap.")

print("\nData cleaning and visualization completed!")
