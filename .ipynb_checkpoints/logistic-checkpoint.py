import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Create & Save Data
data = {
    'Hours': [1, 2, 3, 4, 5, 6, 7],
    'Passed': [0, 0, 0, 1, 1, 1, 1]
}
df = pd.DataFrame(data)
df.to_csv('passed.csv', index=False)

# Step 2: Load Data
data = pd.read_csv("passed.csv")
x = data["Hours"].values
y = data["Passed"].values

# Step 3: Sigmoid Function (vectorized)
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Step 4: Prediction
def predict(x, m, b):
    return sigmoid(m * x + b)

# Step 5: Loss Function
def compute_loss(y, y_pred):
    n = len(y)
    y_pred = np.clip(y_pred, 1e-9, 1 - 1e-9)  # Avoid log(0)
    return - (1/n) * np.sum(y * np.log(y_pred) + (1-y) * np.log(1-y_pred))

# Step 6: Gradient Descent
def gradient_descent(x, y, m, b, learning_rate, iterations):
    n = len(y)
    for i in range(iterations):
        y_pred = predict(x, m, b)
        dm = (1/n) * np.dot(x, (y_pred - y))
        db = (1/n) * np.sum(y_pred - y)
        m -= learning_rate * dm
        b -= learning_rate * db

        if i % 100 == 0:
            loss = compute_loss(y, y_pred)
            print(f"Iteration {i}, Loss: {loss:.4f}")
    return m, b

# Step 7: Train Model
m_init, b_init = 0, 0
m, b = gradient_descent(x, y, m_init, b_init, learning_rate=0.1, iterations=1000)

# Step 8: Output Results
print("Final slope (m):", m)
print("Final intercept (b):", b)

# Step 9: Visualization
plt.scatter(x, y, color='red', label='Data points')
x_range = np.linspace(min(x), max(x), 100)
plt.plot(x_range, predict(x_range, m, b), label='Logistic Regression', color='blue')
plt.xlabel("Hours Studied")
plt.ylabel("Passed (1) / Not Passed (0)")
plt.legend()
plt.show()
