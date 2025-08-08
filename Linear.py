 import pandas as pd
import numpy as np
import  matplotlib.pyplot as plt 
import os 
data = {
    'area' : [1000, 1500, 2000, 2500, 3000, 3500, 4000],
    'price': [200000, 250000, 300000, 350000, 400000, 450000, 500000]
}

df = pd.DataFrame(data)
df.to_csv('house_data.csv', index=False)

# this is for reading data
data = pd.read_csv('house_data.csv')
x = data['area'].values
y = data['price'].values

#initialize Parameters
m = 0 #slope
b = 0 #intercept
learning_rate = 0.01
epochs = 1000
n = len(x)

#Prediciton function
def predict(x,m,b):
    return m*x+b

#cost function
def compute_cost(x,y,m,b):
    y_pred = predict(x,m,b)
    return np.mean((y - y_pred) ** 2)

#gradient Descent 
for _ in range(epochs):
    y_pred = predict(x, m, b)
    dm = (-2/n) * np.sum(x * (y - y_pred))
    db = (-2/n) * np.sum(y - y_pred)

    m -= learning_rate * dm
    b -= learning_rate * db


#print result
print("Slope (m):", m)
print("Intercept(b):", b)
print("Final Cost:", compute_cost(x, y, m, b))

# Step 8: Visualization
plt.scatter(x, y, color='blue', label='Data Points')
plt.plot(x, predict(x, m, b), color='red', label='Regression Line')
plt.xlabel("Area (normalized)")
plt.ylabel("Price")
plt.legend()
plt.show()
