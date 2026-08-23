import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("logistics_data.csv")

print(df.head())
print(df.describe())
print(df["On_Time"].value_counts())

# Cost efficiency
df["Cost_per_Unit"] = df["Transport_Cost"] / df["Shipment_Volume"]

# Delivery-time distribution
plt.hist(df["Delivery_Days"], bins=8)
plt.title("Distribution of Delivery Time")
plt.xlabel("Delivery Time (days)")
plt.ylabel("Number of Shipments")
plt.show()

# Volume vs cost
plt.scatter(df["Shipment_Volume"], df["Transport_Cost"])
plt.title("Shipment Volume vs Transport Cost")
plt.xlabel("Shipment Volume")
plt.ylabel("Transport Cost")
plt.show()

# On-time performance
df["On_Time"].value_counts().plot(kind="bar")
plt.title("On-Time vs Delayed Shipments")
plt.xlabel("Delivery Status")
plt.ylabel("Number of Shipments")
plt.show()
