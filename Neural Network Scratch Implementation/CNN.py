import numpy as np

# Fix randomness for reproducibility
np.random.seed(101)

# Synthetic Dataset Creator (Bar pattern vs. Square block)

def make_custom_images(total=400, size=8): # total images, size x size pixels
    data = [] # to hold image data
    targets = [] # to hold labels

    for idx in range(total): # for each image
        canvas = np.zeros((size, size)) # blank canvas

        # Class A: Horizontal stripe across the middle
        if idx < total // 2:
            mid = size // 2
            canvas[mid-1:mid+1, :] = 1
            targets.append(0)

        # Class B: Small square in top-left corner
        else:
            canvas[0:3, 0:3] = 1
            targets.append(1)

        data.append(canvas)

    data = np.array(data).reshape(total, 1, size, size) # reshape for CNN input
    targets = np.array(targets)

    return data, targets


X, y = make_custom_images(400) # Create dataset

# Convert labels → one-hot format
K = 2
y_onehot = np.eye(K)[y] # one-hot encoding for 2 classes


# Activation helpers and loss functions for CNN

def relu_fn(z): # ReLU activation function
    return np.maximum(0, z) # element-wise max between 0 and z

def relu_grad(z): # gradient of ReLU because we need it in backprop
    return (z > 0).astype(float) # derivative is 1 for z > 0, else 0

def softmax_fn(z): # Softmax activation function
    shifted = z - np.max(z, axis=1, keepdims=True) # for numerical stability we shift for max
    expz = np.exp(shifted)
    return expz / np.sum(expz, axis=1, keepdims=True) # normalize to get probabilities

def ce_loss(y_true, y_pred): # Cross-entropy loss function for multi-class
    eps = 1e-8 # small constant to avoid log(0)
    return -np.mean(np.sum(y_true * np.log(y_pred + eps), axis=1)) # average cross-entropy loss over samples

# Completely rewritten CNN class

class MiniConvNet: # A simple CNN with one conv layer + ReLU + FC + Softmax
    def __init__(self, img_dim=8, lr=0.03): # initialize network
        self.lr = lr # learning rate taken as input

        # 1 filter of size 3x3
        self.kernel = np.random.randn(1, 3, 3) * 0.12
        self.k_bias = np.zeros((1, 1))

        # FC layer input: 6x6 = 36
        self.w_fc = np.random.randn(36, K) * 0.12
        self.b_fc = np.zeros((1, K))

    # Convolution forward pass
    def conv_pass(self, imgs): # imgs: (b, 1, 8, 8) → output: (b, 1, 6, 6)
        
        b = imgs.shape[0] # batch size
        result = np.zeros((b, 1, 6, 6))

        for n in range(b): # looping for each image in batch 
            for r in range(6): # row index for output
                for c in range(6): # column index for output
                    patch = imgs[n, 0, r:r+3, c:c+3]
                    result[n, 0, r, c] = np.sum(patch * self.kernel) + self.k_bias

        return result


    # Convolution backward pass
    def conv_back(self, imgs, grad_out): # imgs: (b,1,8,8), grad_out: (b,1,6,6)
        df = np.zeros_like(self.kernel) # gradient for filter
        db = np.zeros_like(self.k_bias) # gradient for bias

        b = imgs.shape[0] # batch size
 
        for n in range(b):
            for r in range(6):
                for c in range(6):
                    patch = imgs[n, 0, r:r+3, c:c+3]
                    df += grad_out[n, 0, r, c] * patch
                    db += grad_out[n, 0, r, c]

        df /= b
        db /= b

        # Update weights
        self.kernel -= self.lr * df
        self.k_bias -= self.lr * db

    # Forward through full network
    def forward(self, imgs): # imgs: (b,1,8,8) → output: (b,K) because of softmax
        self.z_conv = self.conv_pass(imgs) # convolutional layer output
        self.h_relu = relu_fn(self.z_conv) # ReLU activation

        b = imgs.shape[0]
        flat = self.h_relu.reshape(b, -1)

        self.logits = flat @ self.w_fc + self.b_fc
        self.probs = softmax_fn(self.logits)

        return self.probs

    # Backward pass
    def backward(self, imgs, y_true): # imgs: (b,1,8,8), y_true: (b,K) for one-hot labels
        b = imgs.shape[0]

        grad_logits = (self.probs - y_true) / b # gradient of softmax cross-entropy loss
        grad_w = self.h_relu.reshape(b, -1).T @ grad_logits # gradient for FC weights
        grad_b = np.sum(grad_logits, axis=0, keepdims=True) # gradient for FC bias

        # Update FC layer
        self.w_fc -= self.lr * grad_w
        self.b_fc -= self.lr * grad_b

        # Backprop into conv layer
        grad_flat = grad_logits @ self.w_fc.T #
        grad_relu = grad_flat.reshape(self.h_relu.shape)
        grad_conv = grad_relu * relu_grad(self.z_conv)

        self.conv_back(imgs, grad_conv)

    def classify(self, imgs):
        return np.argmax(self.forward(imgs), axis=1)

# Training Loop for CNN

model = MiniConvNet(lr=0.04) # initialize CNN model
epochs = 180 # number of epochs
batch = 32 # batch size

for ep in range(epochs): # training loop for each epoch

    order = np.random.permutation(len(X)) # shuffle data
    X_shuf = X[order]
    y_shuf = y_onehot[order]

    for s in range(0, len(X), batch):
        e = s + batch
        xb = X_shuf[s:e]
        yb = y_shuf[s:e]

        model.forward(xb)
        model.backward(xb, yb)

    if (ep + 1) % 20 == 0:
        p = model.forward(X)
        L = ce_loss(y_onehot, p)
        acc = np.mean(np.argmax(p, axis=1) == y)

        print(f"[Epoch {ep+1}]  Loss: {L:.5f}   Accuracy: {acc:.3f}")