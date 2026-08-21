import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

X = np.array([
    [1, 1, 0],
    [1, 0, 1],
    [0, 1, 0],
    [1, 1, 0]
])

y = np.array([[1], [0], [0], [1]])

np.random.seed(42)

weights_hidden = np.random.uniform(-1, 1, (3, 4)) 
weights_output = np.random.uniform(-1, 1, (4, 1))

epochs = 5000
learning_rate = 0.5

for epoch in range(epochs):
    hidden_layer = sigmoid(np.dot(X, weights_hidden))
    output_layer = sigmoid(np.dot(hidden_layer, weights_output))
    
    error = y - output_layer
    
    d_output = error * sigmoid_derivative(output_layer)
    weights_output += np.dot(hidden_layer.T, d_output) * learning_rate
    
    error_hidden = np.dot(d_output, weights_output.T)
    d_hidden = error_hidden * sigmoid_derivative(hidden_layer)
    weights_hidden += np.dot(X.T, d_hidden) * learning_rate

print("Training Complete!\n")
print("Target Answers: \n[1] \n[0] \n[0] \n[1] \n")
print("Network's Final Predictions:")
for prediction in output_layer:
    print(f"[{prediction[0]:.4f}]")