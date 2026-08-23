import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("logistics_week4_dataset.csv")

features = ["Distance_km","Shipment_Volume","Transport_Cost",
            "Traffic_Level","Weather_Delay","Warehouse_Delay"]
X = df[features]
y = df["Delivery_Time_Days"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

model = RandomForestRegressor(
    n_estimators=200, max_depth=8, min_samples_leaf=2, random_state=42
)
model.fit(X_train, y_train)
pred = model.predict(X_test)

mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2:", r2)

importance = pd.Series(model.feature_importances_, index=features)
print(importance.sort_values(ascending=False))
