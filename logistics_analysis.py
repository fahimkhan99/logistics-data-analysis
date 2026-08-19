# Logistics Data Analysis - YuvaIntern Week 1
# Strategic Planning and Data Exploration in Logistics

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Project Objective
# --------------------------------------------------
# The objective is to analyze logistics delivery data
# and identify factors affecting delivery performance,
# cost, and customer satisfaction.

# --------------------------------------------------
# 2. Sample Logistics Dataset
# --------------------------------------------------

data = {
    "Order_ID": [101, 102, 103, 104, 105, 106, 107, 108, 109, 110],
    "Distance_km": [12, 25, 8, 40, 18, 30, 15, 50, 22, 35],
    "Delivery_Time_hr": [1.5, 2.8, 1.0, 4.5, 2.0, 3.2, 1.8, 5.5, 2.5, 3.8],
    "Shipping_Cost": [120, 250, 90, 450, 180, 320, 150, 550, 220, 380],
    "On_Time": [1, 1, 1, 0, 1, 1, 1, 0, 1, 1],
    "Customer_Rating": [5, 4, 5, 2, 4, 5, 4, 2, 4, 5]
}

df = pd.DataFrame(data)

print("Logistics Dataset:")
print(df)

# --------------------------------------------------
# 3. Data Quality Check
# --------------------------------------------------

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nBasic Statistics:")
print(df.describe())

# --------------------------------------------------
# 4. Key Performance Indicators (KPIs)
# --------------------------------------------------

# KPI 1: On-Time Delivery Rate
on_time_rate = df["On_Time"].mean() * 100

# KPI 2: Average Delivery Time
average_delivery_time = df["Delivery_Time_hr"].mean()

# KPI 3: Average Shipping Cost
average_shipping_cost = df["Shipping_Cost"].mean()

# KPI 4: Average Customer Rating
average_rating = df["Customer_Rating"].mean()

print("\nKey Performance Indicators:")
print(f"On-Time Delivery Rate: {on_time_rate:.2f}%")
print(f"Average Delivery Time: {average_delivery_time:.2f} hours")
print(f"Average Shipping Cost: Rs. {average_shipping_cost:.2f}")
print(f"Average Customer Rating: {average_rating:.2f}/5")

# --------------------------------------------------
# 5. Exploratory Analysis
# --------------------------------------------------

# Relationship between distance and delivery time
correlation = df["Distance_km"].corr(df["Delivery_Time_hr"])

print("\nCorrelation Analysis:")
print(
    f"Correlation between distance and delivery time: "
    f"{correlation:.2f}"
)

# --------------------------------------------------
# 6. Identify Delayed Deliveries
# --------------------------------------------------

delayed_orders = df[df["On_Time"] == 0]

print("\nDelayed Orders:")
print(delayed_orders)

# --------------------------------------------------
# 7. Visualization
# --------------------------------------------------

plt.figure(figsize=(8, 5))
plt.scatter(
    df["Distance_km"],
    df["Delivery_Time_hr"]
)

plt.xlabel("Distance (km)")
plt.ylabel("Delivery Time (hours)")
plt.title("Distance vs Delivery Time")
plt.grid(True)
plt.show()

# --------------------------------------------------
# 8. Strategic Recommendations
# --------------------------------------------------

print("\nStrategic Recommendations:")

print("1. Optimize delivery routes to reduce travel distance.")
print("2. Monitor delayed orders and identify common causes.")
print("3. Use historical data to improve delivery time prediction.")
print("4. Monitor shipping cost for different delivery distances.")
print("5. Track customer ratings to improve service quality.")

# --------------------------------------------------
# 9. Future Data Science Approach
# --------------------------------------------------

print("\nFuture Data Science Roadmap:")

print("Step 1: Collect logistics and delivery data.")
print("Step 2: Clean missing values and incorrect records.")
print("Step 3: Perform Exploratory Data Analysis (EDA).")
print("Step 4: Create visualizations and identify trends.")
print("Step 5: Apply regression for delivery-time prediction.")
print("Step 6: Use clustering to group similar delivery routes.")
print("Step 7: Apply optimization techniques for route planning.")
print("Step 8: Generate business recommendations.")
