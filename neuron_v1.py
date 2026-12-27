x = 4
w = 3
b = 2

prediction = x * w + b
print(prediction)

target = 20 
loss = (target - prediction)**2 
print(loss)

learning_rate = 0.01

for i in range(10):
    gradient = 32 * w - 144
    #print(gradient)
    w = w - learning_rate * gradient 
    print(w)

new_prediction = x * w + b
print(new_prediction)