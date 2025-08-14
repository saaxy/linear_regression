#  Boston Housing Linear Regression with Train–Test Split

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Load the dataset
boston = fetch_openml(name="boston", version=1, as_frame=True)
X = boston.data.astype(float)       # All feature columns
y = boston.target.astype(float)  # Target column: median house value

# Optional: quickly inspect
print(f"Feature matrix shape: {X.shape}, Target vector shape: {y.shape}")

# 2. Split into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print(f"Train set: X={X_train.shape}, y={y_train.shape}")
print(f"Test set:  X={X_test.shape}, y={y_test.shape}")

# 3. Create and fit the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Make predictions on the test set
y_pred = model.predict(X_test)

# 5. Evaluate the model
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"Mean Squared Error (MSE):     {mse:.3f}")
print(f"Mean Absolute Error (MAE):    {mae:.3f}")

# 6. Optional: visualize true vs. predicted values
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, c='blue', edgecolor='k', alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
         'r--', linewidth=2)
plt.xlabel("True MEDV ($1000's)")
plt.ylabel("Predicted MEDV ($1000's)")
plt.title("True vs. Predicted Median House Value")
plt.tight_layout()
plt.show()
