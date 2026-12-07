data = {
    "AT": [20, 25, 30],
    "V": [45, 50, 60],
    "AP": [1010, 1012, 1008],
    "RH": [65, 75, 75],
    "PE": [463.5, 453.1, 439.9]
}


import pandas as pd

df = pd.DataFrame(data)

print("DataFrame:",df)
print("Shape:",df.shape)

print("Column Names:",df.columns)
print("Data Types:",df.dtypes)

X = df[["AT", "V", "AP", "RH"]]

print("Features:")
print(X)
print("X Shape:", X.shape)
print("X Type:", type(X))

y = df["PE"]

print("Target:")
print(y)
print("y Shape:", y.shape)
print("y Type:", type(y))

df["PE"]
df[["PE"]]

X_array = X.to_numpy()
y_array = y.to_numpy()

print("X Array:", X_array)
print("y Array:", y_array)

print("X Array Shape:", X_array.shape)
print("y Array Shape:", y_array.shape)

print("X Array Type:", type(X_array))
print("y Array Type:", type(y_array))