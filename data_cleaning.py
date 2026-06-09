# Load data & explore basic information
import pandas as pd
import numpy as np
from datetime import datetime

df = pd.read_csv('marketing_campaign.csv', sep='\t')    # Tab-separated
print("Shape:", df.shape)   #(2240, 29)
print("\nMissing values:")  # Income: 24
print(df.isnull().sum()[df.isnull().sum()>0])   
    # total number of each columns missing values + extract columns with missing values
print("\nDtypes:")
print(df.dtypes)

# Dropping the rows (observations) of missing income
missing_income = df['Income'].isnull().sum()
missing_income_pct = missing_income / len(df) * 100
print("Missing Income percentage:", missing_income_pct) #1.07 percent
df = df.dropna(subset = ['Income'])     # Shape = 2216 after dropping

# Drop meaningless columns 
df.drop(columns = ['ID', 'Z_CostContact', 'Z_Revenue'], inplace = True)

# Outliers
df = df[df['Year_Birth'] >= 1900]   # Born before 1900

# Using outlier equation will exclude high-spending customers which are techn the targets in this case 
# We can see that all incomes are below 200,000
print(df['Income'].sort_values(ascending = False).head(10))
df = df[df['Income'] <= 200_000]    # 2213

# Convert Dt_Customer to datetime
df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'],dayfirst = True)
# Use the latest customer enrollment date + 1 day as reference 
ref_date = df['Dt_Customer'].max() + pd.Timedelta(days = 1)

df['Days_Customer'] = (ref_date - df['Dt_Customer']).dt.days

# Age based on reference date
df['Age'] = ref_date.year-df['Year_Birth']
df.drop(columns=['Year_Birth'], inplace=True)

# Drop original date colum
df.drop(columns = ['Dt_Customer'], inplace = True)  # ref_date = 2016-06-30

print("Reference date,", ref_date)

# Clean Marital_Status
marital_map = {
    'Married': 'Married', 'Together': 'Together',
    'Single': 'Single', 'Divorced': 'Divorced',
    'Widow': 'Widow', 'Alone': 'Single',
    'Absurd': 'Single', 'YOLO': 'Single',
}
df['Marital_Status'] = df['Marital_Status'].map(marital_map)

# Clean Education
edu_map = {
    'Basic':'Basic', 'Graduation': 'Graduation', '2n Cycle': 'Master',
    'Master': 'Master', 'PhD': 'PhD',
}
df['Education'] = df['Education'].map(edu_map)

# TotalSpending - **predicting target variable**
spending_cols = ['MntWines', 'MntFruits', 'MntMeatProducts',
                 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
df['TotalSpending'] = df[spending_cols].sum(axis=1)

# ProbAccpCmp - (probability of accepting past 5 campaigns, excluding response)
cmp_cols = ['AcceptedCmp1', 'AcceptedCmp2', 'AcceptedCmp3',
            'AcceptedCmp4', 'AcceptedCmp5']
df['ProbAccpCmp'] = df[cmp_cols].sum(axis=1)/5

# ProbAccpCmp_plusone - (includes Response, 6 total) - cannot be used for response prediction
df['ProbAccpCmp_plusone'] = df[cmp_cols + ['Response']].sum(axis=1) / 6

# Number of Children they have and HasChild
df['Children'] = df['Kidhome'] + df['Teenhome']
df['HasChild'] = (df['Children'] > 0).astype(int)

# Save cleaned data
df.to_csv('marketing_campaign_cleaned.csv', index=False)
print("Final shape:", df.shape)
print("Columns:", df.columns.tolist())