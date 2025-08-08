import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = {
    'date': ["2025-08-01","2025-08-02","2025-08-03","2025-08-04","2025-08-05","2025-08-06","2025-08-07"],
    'temp' : [30,32,29,35,33,31,34]
}

df = pd.DataFrame(data)
df.to_csv("temp.csv", index=False)


data = pd.read_csv("temp.csv", parse_dates=["date"])
print("First 5 Rows:\n", df.head())
print("\nSummary\n", df.describe())

temps = df["temp"].to_numpy()
avg_temp = np.mean(temps)
max_temp = np.max(temps)
min_temp = np.min(temps)

print(f"\nAverage Temp: {avg_temp:.2f}°C")
print(f"Max Temp: {max_temp}°C")
print(f"Min Temp: {min_temp}°C")

df["Above_avg"] = df["temp" > avg_temp]

plt.figure(figsize=(8,5))
plt.plot(df["date"], df["temp"], marker="o", label="Temperature")
plt.axhline(avg_temp, color="red", linestyle="--", label=f"Avg Temp: {avg_temp:.2f}°C")

plt.scatter(df.loc[df["above_avg"], "date"],
            df.loc[df["above_avg"], "temp"],
            color="orange", label="Above Average")

plt.title("Daily temperature Analysis")
plt.xlabel("Date")
plt.ylabel("Temperature (C)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()