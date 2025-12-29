import numpy as np

np.random.seed(42)

#create a spiral dataset for classification
def make_spiral(samples_per_class=200, num_classes=2): #2 classes of spirals
    total_samples = samples_per_class * num_classes #total samples
    X = np.zeros((total_samples, 2)) #data matrix
    y = np.zeros(total_samples, dtype=int) #labels
 
    for class_idx in range(num_classes): # for each class
        # angular region for each class
        angles = np.linspace(0, 4 * np.pi, samples_per_class) + np.random.randn(samples_per_class) * 0.2 # add noise to angles in order to make the spirals less perfect
        radius = np.linspace(0.0, 1.0, samples_per_class) # radius from center to edge

        start = class_idx * samples_per_class
        end = start + samples_per_class

        # spiraling outward
        X[start:end, 0] = radius * np.sin(angles)
        X[start:end, 1] = radius * np.cos(angles)
        y[start:end] = class_idx

    return X, y


# load dataset
inputs, labels = make_spiral()
num_classes = 2

# one-hot encoding
labels_onehot = np.eye(num_classes)[labels] # convert labels to one-hot encoding


#activation functions and loss functions for the ANN
def relu_act(x): # ReLU activation function
    return np.maximum(0, x) # element-wise maximum between 0 and x

def relu_grad(x): # gradient of ReLU
    return (x > 0).astype(float) # derivative is 1 for x > 0, else 0

def softmax_act(z): # Softmax activation function
    shifted = z - np.max(z, axis=1, keepdims=True) # for numerical stability
    exp_vals = np.exp(shifted) # exponentiate shifted values
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)

def loss_ce(ytrue, ypred): # Cross-entropy loss
    eps = 1e-9 # small constant to avoid log(0)
    return -np.mean(np.sum(ytrue * np.log(ypred + eps), axis=1))


#ANN with one hidden layer and softmax
class NeuralClassifier: # Neural Network Classifier
    def __init__(self, in_features, hidden_nodes, out_features, lr=0.01): # initialize the network
        self.learning_rate = lr

        self.W1 = np.random.randn(in_features, hidden_nodes) / np.sqrt(in_features) # This is the weight matrix for the initialization
        self.b1 = np.zeros((1, hidden_nodes)) # bias vector for the hidden layer

        self.W2 = np.random.randn(hidden_nodes, out_features) / np.sqrt(hidden_nodes) # This is the weight matrix for the initialization
        self.b2 = np.zeros((1, out_features)) # bias vector for the output layer

    # forward propagation
    def forward(self, batch): # forward pass through the network
        self.z1 = batch @ self.W1 + self.b1 # linear transformation for hidden layer
        self.h1 = relu_act(self.z1)

        self.z2 = self.h1 @ self.W2 + self.b2 # linear transformation for output layer
        self.out = softmax_act(self.z2) # softmax activation for output layer

        return self.out

    # backward propagation
    def backward(self, batch, y_true): # backward pass to compute gradients and update weights
        n = batch.shape[0]

        grad_out = (self.out - y_true) / n  # derivative of softmax cross-entropy # loss gradient

        grad_W2 = self.h1.T @ grad_out # gradient for W2
        grad_b2 = np.sum(grad_out, axis=0, keepdims=True)

        grad_hidden_layer = grad_out @ self.W2.T
        grad_hidden_layer *= relu_grad(self.z1)

        grad_W1 = batch.T @ grad_hidden_layer
        grad_b1 = np.sum(grad_hidden_layer, axis=0, keepdims=True)

        # update
        self.W2 -= self.learning_rate * grad_W2
        self.b2 -= self.learning_rate * grad_b2

        self.W1 -= self.learning_rate * grad_W1
        self.b1 -= self.learning_rate * grad_b1

    def predict(self, batch):
        return np.argmax(self.forward(batch), axis=1)


# training the ANN
model = NeuralClassifier( # initialize the neural network
    in_features=2,
    hidden_nodes=20,
    out_features=2,
    lr=0.05
)

epochs = 500 # number of training epochs
batch_size = 50 # size of each mini-batch

for epoch in range(epochs): # training loop for each epoch
    idx = np.random.permutation(len(inputs))
    shuffled_x = inputs[idx]
    shuffled_y = labels_onehot[idx]

    for s in range(0, len(inputs), batch_size): # mini-batch training
        x_batch = shuffled_x[s:s+batch_size]
        y_batch = shuffled_y[s:s+batch_size]

        model.forward(x_batch)
        model.backward(x_batch, y_batch)

    if (epoch + 1) % 50 == 0: #condition to print every 50 epochs
        preds = model.forward(inputs)
        loss = loss_ce(labels_onehot, preds)
        accuracy = np.mean(np.argmax(preds, axis=1) == labels)

        print(f"Epoch {epoch+1}/{epochs} - Loss: {loss:.4f} - Accuracy: {accuracy:.3f}")