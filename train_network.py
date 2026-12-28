x = 4
target = 20 #for target function y = 5x

w1 = 2
b1 = 1

w2 = 3
b2 = -2

learning_rate = 0.001

for epoch in range(1000):
   
    h = w1 * x + b1
    y = w2 * h + b2

    loss = (y - target)**2

    gradient_w1 = 2 * (y - target) * w2 * x
    gradient_w2 = 2 * (y - target) * h
    gradient_b1 = 2 * (y - target) * w2
    gradient_b2 = 2 * (y - target)

    w1 = w1 - learning_rate * gradient_w1
    w2 = w2 - learning_rate * gradient_w2
    b1 = b1 - learning_rate * gradient_b1
    b2 = b2 - learning_rate * gradient_b2

    # if epoch % 100 == 0:
    #     print(epoch, loss)

# h = w1 * x + b1
# y = w2 * h + b2

print("Final weight1:", w1, "Final bias1:", b1)
print("Final weight2:", w2, "Final bias2:", b2)
print("Loss:", loss)
# print("Final prediction:", y)
# print("Target:", target)
