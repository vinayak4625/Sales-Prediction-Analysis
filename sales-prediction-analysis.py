# ==========================================
# 1. IMPORT LIBRARIES
# ==========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

import warnings
warnings.filterwarnings('ignore')

print("Libraries imported successfully!")

# ==========================================
# 2. GENERATE SYNTHETIC SALES DATASET
# ==========================================
np.random.seed(42)

n_samples = 500

data = {
    'TV_Advertising': np.random.uniform(10, 300, n_samples),
    'Radio_Advertising': np.random.uniform(5, 100, n_samples),
    'Social_Media_Advertising': np.random.uniform(1, 80, n_samples),
    'Discount_Percentage': np.random.uniform(0, 40, n_samples)
}

df = pd.DataFrame(data)

# Generate Sales with realistic relationships
df['Sales'] = (
    (df['TV_Advertising'] * 0.08) +
    (df['Radio_Advertising'] * 0.12) +
    (df['Social_Media_Advertising'] * 0.15) +
    (df['Discount_Percentage'] * 0.5) +
    np.random.normal(0, 3, n_samples)
)

# Limit sales values
df['Sales'] = np.clip(df['Sales'], 0, None)

print("\n--- First 5 Rows of Dataset ---")
print(df.head())

# ==========================================
# 3. EXPLORATORY DATA ANALYSIS
# ==========================================
plt.figure(figsize=(15, 5))

# TV Advertising vs Sales
plt.subplot(1, 3, 1)
sns.scatterplot(x='TV_Advertising', y='Sales', data=df, color='blue')
plt.title('TV Advertising vs Sales')

# Radio Advertising vs Sales
plt.subplot(1, 3, 2)
sns.scatterplot(x='Radio_Advertising', y='Sales', data=df, color='green')
plt.title('Radio Advertising vs Sales')

# Sales Distribution
plt.subplot(1, 3, 3)
sns.histplot(df['Sales'], bins=20, kde=True, color='purple')
plt.title('Sales Distribution')

plt.tight_layout()
plt.show()

# ==========================================
# 4. DATA PREPROCESSING
# ==========================================
X = df.drop('Sales', axis=1)
y = df['Sales']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\n--- Data Splitting ---")
print(f"Training Data Shape: {X_train.shape}")
print(f"Testing Data Shape: {X_test.shape}")

# ==========================================
# 5. TRAIN MACHINE LEARNING MODEL
# ==========================================
model = LinearRegression()

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

print("\nModel Training Complete!")

# ==========================================
# 6. MODEL EVALUATION
# ==========================================
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n--- Model Evaluation ---")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R² Score: {r2:.4f}")

# ==========================================
# 7. VISUALIZE ACTUAL VS PREDICTED SALES
# ==========================================
plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, color='teal', alpha=0.7)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--',
    lw=2
)

plt.xlabel('Actual Sales')
plt.ylabel('Predicted Sales')
plt.title('Actual vs Predicted Sales')

plt.show()

# ==========================================
# 8. DISPLAY FEATURE IMPORTANCE
# ==========================================
importance = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})

importance = importance.sort_values(
    by='Coefficient',
    ascending=False
)

print("\n--- Feature Importance ---")
print(importance)

# ==========================================
# 9. SAMPLE PREDICTION
# ==========================================
sample_data = pd.DataFrame({
    'TV_Advertising': [150],
    'Radio_Advertising': [40],
    'Social_Media_Advertising': [30],
    'Discount_Percentage': [20]
})

predicted_sales = model.predict(sample_data)

print("\n--- Sample Sales Prediction ---")
print(f"Predicted Sales: {predicted_sales[0]:.2f}")