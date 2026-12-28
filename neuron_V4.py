import numpy as np

inputs = np.array([1, 2, 3])
weights = np.array([
    [4, -1, 2],
    [1, 3, -2]
])

biases = np.array([-10, 1])

def relu(z):
    return np.maximum(0,z)

z = np.dot(weights, inputs) + biases
# print(z)

y = relu(z)   

weights2 = np.array([[2, 1]])
biases2 = np.array([1])

z2 = np.dot(weights2, y) + biases2

y2 = relu(z2)
print(y2)

