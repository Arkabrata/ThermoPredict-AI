import numpy as np

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

print("Vector A:", a)
print("Vector B:", b)

print("Addition:", a + b)
print("Subtraction:", a - b)
print("Multiplication:", a * b)
print("Dot Product:", np.dot(a, b))

print("Shape:", a.shape)
print("Dimensions:", a.ndim)