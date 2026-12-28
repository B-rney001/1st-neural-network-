import numpy as np

inputs = np.array([1, 2, 3, 4, 5])
targets = np.array([0, 0, 2, 4, 6]) #for target function y = max(0, 2x-4)

w1 = 2
b1 = -4

w2 = 3
b2 = 0

learning_rate = 0.001

for i in range(10000):

    z = w1 * inputs + b1
    h = np.maximum(0, z)
    y = w2 * h + b2

    loss = np.mean((y - targets)**2)

    errors = y - targets 

    Mgrad_w1 = np.mean(2 * errors * w2 * inputs * (z > 0).astype(float)) 
    Mgrad_w2 = np.mean(2 * (y - targets) * h)
    Mgrad_b1 = np.mean(2 * (y - targets) * w2 * (z > 0).astype(float))
    Mgrad_b2 = np.mean(2 * (y - targets))
    
    w1 = w1 - learning_rate * Mgrad_w1
    w2 = w2 - learning_rate * Mgrad_w2
    b1 = b1 - learning_rate * Mgrad_b1
    b2 = b2 - learning_rate * Mgrad_b2

    if i % 300 == 0:
        print(i, loss) 


z = w1 * inputs + b1
h = np.maximum(0, z)
y = w2 * h + b2

print("Hidden values:", z)
print("Predictions:", y)
print("Targets:", targets)
