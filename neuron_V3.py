inputs = [2, 4]
targets = [8, 14]

w = 1
b = 0

total_error = 0 
total_gradient = 0

for i in range(10000):
    total_error = 0
    total_weight_gradient = 0
    total_bias_gradient = 0 

    for x, target in zip(inputs, targets):
        prediction = w * x + b
        sq_error = (target - prediction)**2 
        total_error = total_error + sq_error
        weight_grad = 2 * x * (prediction - target)
        total_weight_gradient = total_weight_gradient + weight_grad
        bias_gradient = 2 * (prediction - target)
        total_bias_gradient = total_bias_gradient + bias_gradient
        #print(prediction)
        #print(sq_error)

    MSE = total_error / len(inputs)
    #print(MSE)
    mean_weight_grad = total_weight_gradient / len(inputs)
    mean_bias_grad = total_bias_gradient / len(inputs)
    #print(mean_grad)

    learning_rate = 0.01
    w = w - learning_rate * mean_weight_grad
    b = b - learning_rate * mean_bias_grad

print(w)
print(b)

test_iput = 7
test_prediction = w * test_iput + b
print(test_prediction)