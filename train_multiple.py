import numpy as np

inputs = np.array([1, 2, 3, 4, 5])
targets = np.array([5, 10, 15, 20, 25]) #for target function y = 5x

w1 = 2
b1 = 1

w2 = 3
b2 = -2

learning_rate = 0.001

for i in range(1000):

    h = w1 * inputs + b1
    y = w2 * h + b2

    loss = np.mean((y - targets)**2)

    errors = y - targets 

    Mgrad_w1 = np.mean(2 * errors * w2 * inputs)
    Mgrad_w2 = np.mean(2 * (y - targets) * h)
    Mgrad_b1 = np.mean(2 * (y - targets) * w2)
    Mgrad_b2 = np.mean(2 * (y - targets))
    
    w1 = w1 - learning_rate * Mgrad_w1
    w2 = w2 - learning_rate * Mgrad_w2
    b1 = b1 - learning_rate * Mgrad_b1
    b2 = b2 - learning_rate * Mgrad_b2

#     if i % 300 == 0:
#         print(i, loss) 

# print('Updated w1:', w1, 'Updated w2:', w2)
# print('Updated b1:', b1, 'Updated b2:', b2)

# print("Predictions:", y)
# print("Loss:", loss)

x_new = 10
h = w1 * x_new + b1
y = w2 * h + b2
print('Prediction:', y)