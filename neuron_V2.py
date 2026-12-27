w = 3
x = 4
b = 2

prediction = w * x + b
print(prediction)

target = 20 
loss = (target - prediction)**2 
print(loss)

learning_rate = 0.01

for i in range(10):
    new_prediction = w * x + b
    gradient = 2 * x * (new_prediction - target)
    b_grad = 2 * (new_prediction - target )
    #print(gradient)
    w = w - learning_rate * gradient 
    b = b - learning_rate * b_grad
    #print(w)

final_prediction = x * w + b
print(final_prediction)
print(b, w)