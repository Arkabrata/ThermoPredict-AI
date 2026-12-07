import numpy as np

X= np.array([
    [20, 45, 1010, 65],
    [25, 50, 1012, 75],
    [30, 60, 1008, 75]

])

W = np.array([
    [-2],
    [-0.3],
    [0.05],
    [0.1]
])

b= 460

print("input matrix X: ", X)
print("X shape: ", X.shape)
print("W Shape:", W.shape)

Y= X @ W + b

print("Predited Output:", Y)
print("Y shape:", Y.shape)