import pandas as pd
df = pd.read_csv('StudentPerformanceFactors.csv')
df.head()
print("\n--- DataFrame Information ---")
df.info()
print("\n--- Missing Values Count ---")
print(df.isnull().sum())
print("\n--- Duplicate Rows Count ---")
print(df.duplicated().sum())

import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
plt.scatter(df['Hours_Studied'], df['Exam_Score'], alpha=0.5)
plt.title('Exam Score vs. Hours Studied')
plt.xlabel('Hours Studied')
plt.ylabel('Exam Score')
plt.grid(True)
plt.show()

from sklearn.model_selection import train_test_split
X = df[['Hours_Studied']]
y = df['Exam_Score']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)
print(f"Model Intercept (b0): {model.intercept_:.2f}")
print(f"Model Coefficient (b1): {model.coef_[0]:.2f}")

import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-squared (R2) Score: {r2:.2f}")
plt.figure(figsize=(12, 8))
plt.scatter(X_test, y_test, color='blue', label='Actual Scores', alpha=0.6)
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Regression Line')
plt.title('Linear Regression: Exam Score vs. Hours Studied')
plt.xlabel('Hours Studied')
plt.ylabel('Exam Score')
plt.legend()
plt.grid(True)
plt.show()

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
poly_reg = PolynomialFeatures(degree=2)
X_poly_train = poly_reg.fit_transform(X_train)
X_poly_test = poly_reg.fit_transform(X_test)
poly_model = LinearRegression()
poly_model.fit(X_poly_train, y_train)
y_poly_pred = poly_model.predict(X_poly_test)
poly_mse = mean_squared_error(y_test, y_poly_pred)
poly_r2 = r2_score(y_test, y_poly_pred)

print("--- Polynomial Regression (Degree 2) Performance ---")
print(f"Mean Squared Error (MSE): {poly_mse:.2f}")
print(f"R-squared (R2) Score: {poly_r2:.2f}")
plt.figure(figsize=(12, 8))
X_test_sorted, y_poly_pred_sorted = zip(*sorted(zip(X_test['Hours_Studied'], y_poly_pred)))
plt.scatter(X_test, y_test, color='blue', label='Actual Scores', alpha=0.6)
plt.plot(X_test_sorted, y_poly_pred_sorted, color='green', linewidth=2, label='Polynomial Regression Curve')
plt.title('Polynomial Regression: Exam Score vs. Hours Studied')
plt.xlabel('Hours Studied')
plt.ylabel('Exam Score')
plt.legend()
plt.grid(True)
plt.show()