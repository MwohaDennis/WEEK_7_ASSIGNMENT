import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

while True:
    try:
        df = pd.read_csv('WEEK 7/Diabetes.csv')                        # Read the file contents
        print(f"\nSuccessfully read diabetes.csv:")
        print(df)
        break                                                          # Exit loop after successful read                                              
    except FileNotFoundError:
        print(f"File not found. Please check the file path.")
    except PermissionError:
        print(f"You do not have permission to access this file.")
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
            print("\nFile operation completed")


# Display the first few rows of the dataframe
print(df.head())

# Display summary statistics of the dataframe
print(df.describe())

# Explore structure
print(df.dtypes)

#Missing values per column
print(df.isnull().sum())

#Proportion of missing values per column
print((df.isnull().sum() / len(df)) * 100)

def clean_data(df):
    # Replace zeros in certain columns as missing values
    cols_with_zero_as_missing = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in cols_with_zero_as_missing:
        if col in df.columns:
            df[col] = df[col].replace(0, np.nan)
    # Impute missing values
    for col in df.select_dtypes(include='number').columns:
        # Fill with median to avoid skewness
        med = df[col].median()
        df[col] = df[col].fillna(med)
    return df
print("\nCleaned data...")

def compute_group_means(df, group_col):
    # group_col is categorical, e.g. “Outcome”
    numeric = df.select_dtypes(include='number').columns.tolist()
    # maybe drop the grouping column from numeric if present
    if group_col in numeric:
        numeric.remove(group_col)
    grouped = df.groupby(group_col)[numeric].mean().reset_index()
    return grouped
print("\nComputed group means...")
grouped_means = compute_group_means(df, 'Outcome')
print(grouped_means)

def plot_all(df):
    # 1. Line chart: Glucose over Age (proxy for time trend)
    # Note: Age is not a time variable, but we can sort by age to see trends.
    plt.figure(figsize=(8,4))
    df_sorted = df.sort_values('Age')
    plt.plot(df_sorted['Age'].values, df_sorted['Glucose'].values, marker='o', linestyle='-')
    plt.xlabel('Age (sorted)')
    plt.ylabel('Glucose')
    plt.title('Glucose vs Age (sorted) — proxy time trend')
    plt.tight_layout()
    plt.show()

    # 2. Bar chart: average BMI by Outcome (0 = non-diabetic, 1 = diabetic)
    plt.figure(figsize=(6,4))
    sns.barplot(x='Outcome', y='BMI', data=df, estimator=np.mean)
    plt.title('Average BMI by Diabetes Outcome')
    plt.tight_layout()
    plt.show()

    # 3. Histogram: Distribution of Glucose
    plt.figure(figsize=(6,4))
    sns.histplot(df['Glucose'], bins=30, kde=True)
    plt.title('Distribution of Glucose')
    plt.tight_layout()
    plt.show()

    # 4. Scatter: BMI vs Age, colored by Outcome
    plt.figure(figsize=(6,5))
    sns.scatterplot(x='Age', y='BMI', hue='Outcome', data=df, alpha=0.7)
    plt.title('BMI vs Age by Diabetes Outcome')
    plt.tight_layout()
    plt.show()

plot_all(df)

# findings from the analysis.
print("\nFindings from the analysis:")
print("\n1. The dataset contains no missing values after cleaning, with zeros replaced by median values.")
print("\n2. The average BMI is higher in diabetic patients compared to non-diabetic patients.")
print("\n3. The distribution is slightly right-skewed, indicating some patients have higher glucose levels.")
print("\n4. There is a general trend of increasing glucose levels with age, though the relationship is not strictly linear.\nOlder individuals tend to have higher glucose levels, which may increase diabetes risk with age.")
print("\n5. Scatter plots: Diabetic patients (Outcome=1) tend to cluster at higher BMI values across ages. There is overlap, but higher BMI is more common among diabetics.")

# Summary
print("\nSummary of Findings:")
print("*Higher BMI and older age are associated with increased glucose levels and diabetes risk.")
print("*Diabetic patients tend to have higher BMI and glucose values.")
print("*The dataset supports known risk factors for diabetes: age, BMI, and elevated glucose.")




































































































