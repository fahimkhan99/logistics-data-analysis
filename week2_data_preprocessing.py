"""
YuvaIntern Week 2
Logistics Data Collection, Cleaning and Preprocessing

Reference dataset:
DataCo SMART SUPPLY CHAIN FOR BIG DATA ANALYSIS
Publicly available through Kaggle.

This script demonstrates a reproducible preprocessing pipeline using
a small representative logistics dataset. The same workflow can be
applied to the full DataCo CSV.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. Data collection / loading
# ---------------------------------------------------------
# For the full public dataset, use:
# df = pd.read_csv("DataCoSupplyChainDataset.csv", encoding="latin1")

# Small representative dataset for demonstrating the pipeline
data = {
    "Order_ID": [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008],
    "Shipping_Mode": ["Standard Class", "First Class", "Second Class", "Standard Class",
                      "Same Day", "Standard Class", "Second Class", "First Class"],
    "Days_Shipping_Real": [3, 2, 5, np.nan, 1, 8, 4, 2],
    "Days_Shipping_Scheduled": [4, 2, 4, 5, 1, 5, 4, 2],
    "Sales": [250.0, 180.0, 320.0, 210.0, np.nan, 275.0, 410.0, 190.0],
    "Order_Profit": [35.0, 22.0, 45.0, -10.0, 30.0, 15.0, 60.0, 20.0],
    "Customer_Rating": [4, 5, 3, 2, 5, np.nan, 4, 5],
    "Delivery_Status": ["On Time", "On Time", "Late", "Late",
                        "On Time", "Late", "On Time", "On Time"]
}

df = pd.DataFrame(data)

print("Initial shape:", df.shape)
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# ---------------------------------------------------------
# 2. Remove duplicate records
# ---------------------------------------------------------
df = df.drop_duplicates()

# ---------------------------------------------------------
# 3. Handle missing numerical values
#    Median is robust to outliers.
# ---------------------------------------------------------
numeric_cols = [
    "Days_Shipping_Real",
    "Sales",
    "Customer_Rating"
]

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# ---------------------------------------------------------
# 4. Validate and handle categorical values
# ---------------------------------------------------------
df["Shipping_Mode"] = df["Shipping_Mode"].str.strip().str.title()
df["Delivery_Status"] = df["Delivery_Status"].str.strip().str.title()

# ---------------------------------------------------------
# 5. Detect outliers using IQR
# ---------------------------------------------------------
def iqr_bounds(series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr

lower, upper = iqr_bounds(df["Days_Shipping_Real"])
outliers = df[
    (df["Days_Shipping_Real"] < lower) |
    (df["Days_Shipping_Real"] > upper)
]

print("\nPotential shipping-time outliers:")
print(outliers[["Order_ID", "Days_Shipping_Real"]])

# Cap extreme values instead of deleting valid logistics records.
df["Days_Shipping_Real"] = df["Days_Shipping_Real"].clip(lower, upper)

# ---------------------------------------------------------
# 6. Feature engineering
# ---------------------------------------------------------
df["Delay_Days"] = (
    df["Days_Shipping_Real"] - df["Days_Shipping_Scheduled"]
)

df["Late_Flag"] = (df["Delay_Days"] > 0).astype(int)

# ---------------------------------------------------------
# 7. Normalization example
# ---------------------------------------------------------
df["Sales_Normalized"] = (
    (df["Sales"] - df["Sales"].min()) /
    (df["Sales"].max() - df["Sales"].min())
)

# ---------------------------------------------------------
# 8. Final quality checks
# ---------------------------------------------------------
print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nDuplicate rows after cleaning:", df.duplicated().sum())

print("\nCleaned dataset:")
print(df)

# ---------------------------------------------------------
# 9. Simple visualization
# ---------------------------------------------------------
df.groupby("Shipping_Mode")["Delay_Days"].mean().sort_values().plot(
    kind="bar",
    title="Average Delivery Delay by Shipping Mode",
    ylabel="Average Delay (days)",
    xlabel="Shipping Mode"
)
plt.tight_layout()
plt.show()

# Optional: save cleaned data
df.to_csv("cleaned_logistics_data.csv", index=False)
