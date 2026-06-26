# Import Libraries
import pandas as pd
from sklearn import linear_model
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
# Load Dataset

df = pd.read_csv('data/co2.csv')
print(df.columns)

# Analysing Data and Cleaning

print(df.info())
print(df.head())
print("Missing Values:")
print(df.isnull().sum())
print("Duplicate Rows:", df.duplicated().sum())

# Data Train-Test Split

X = df[['Engine_Size(L)','Cylinders',
        'Fuel_Consumption_City(L/100 km)', 'Fuel_Consumption_Hwy(L/100 km)','Fuel_Consumption_Comb(L/100 km)',
        'Fuel_Consumption_Comb(mpg)']]
Y = df['CO2_Emissions(g/km)']


X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Model training

lr = linear_model.LinearRegression()
lr.fit(X_train, Y_train)

# Model evaluation

predict = lr.predict(X_test)
print(predict)
print(lr.coef_)
print(lr.intercept_)
print("R2:", lr.score(X_test, Y_test))

print(lr.score(X_train, Y_train))
print(lr.score(X_test, Y_test))

from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

mae = mean_absolute_error(Y_test, predict)
mse = mean_squared_error(Y_test, predict)
rmse = np.sqrt(mse)

print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)

# Graphical Representation

plt.figure(figsize=(8, 6))

plt.scatter(Y_test, predict, alpha=0.6)

plt.plot(
    [Y_test.min(), Y_test.max()],
    [Y_test.min(), Y_test.max()],
    color="red",
    linewidth=2,
    label="Perfect Prediction Line"
)

plt.xlabel("Actual CO2 Emissions")
plt.ylabel("Predicted CO2 Emissions")
plt.title("Actual vs Predicted CO2 Emissions")
plt.legend()

plt.savefig("images/actual_vs_predicted.png")
plt.show()