import numpy as np

np.random.seed(123)


# classify sequences based on whether the longest run of 1s
# is ODD length (label = 1) or EVEN length (label = 0)

def make_runlength_dataset(total=500, seq_len=8): # total sequences, length of each sequence
    seqs = [] # list to hold sequences
    labs = [] # list to hold labels

    for _ in range(total): # looping for each sequence
        s = np.random.randint(0, 2, seq_len) # random binary sequence
        seqs.append(s)

        # compute longest run of consecutive 1s
        longest = 0
        current = 0
        for v in s:
            if v == 1:
                current += 1
                longest = max(longest, current)
            else:
                current = 0

        labs.append(longest % 2)     # odd → 1, even → 0

    return np.array(seqs), np.array(labs)


X, y = make_runlength_dataset(500) # create dataset

# one-hot encoding
C = 2
y_oh = np.eye(C)[y] # convert labels to one-hot encoding


# Helper functions

def softmax_fn(z): # Softmax activation function for output layer
    z2 = z - np.max(z, axis=1, keepdims=True) # for numerical stability
    e = np.exp(z2) # exponentiate shifted values to avoid large numbers
    return e / np.sum(e, axis=1, keepdims=True) # normalize to get probabilities


def nll_loss(y_true, y_pred): # Negative log-likelihood loss
    eps = 1e-9 # small constant to avoid log(0)
    return -np.mean(np.sum(y_true * np.log(y_pred + eps), axis=1)) # average cross-entropy loss over samples


def act_tanh(z): # Tanh activation function for hidden layer
    return np.tanh(z)


def act_tanh_grad(z): # Gradient of tanh activation
    return 1 - np.tanh(z) ** 2


# RNN CLASS (Elman-style)

class RecurrentClassifier: # RNN for sequence classification (Elman-style)

    def __init__(self, inp_dim=1, hid_dim=20, out_dim=2, lr=0.02): # initialize network
        self.lr = lr # learning rate
        self.hsz = hid_dim #hidden layer size

        # recurrent weights
        self.W_in = np.random.randn(inp_dim, hid_dim) * 0.12 # input to hidden weights
        self.W_h = np.random.randn(hid_dim, hid_dim) * 0.12 # hidden to hidden (recurrent) weights
        self.b_h = np.zeros((1, hid_dim)) # hidden bias

        # output layer
        self.W_out = np.random.randn(hid_dim, out_dim) * 0.12 # hidden to output weights
        self.b_out = np.zeros((1, out_dim)) # output bias

    # Forward pass over full sequence
    def forward(self, batch_seq): # batch_seq: (B, T) where B=batch size, T=sequence length
        B, T = batch_seq.shape
        self.states = np.zeros((B, T + 1, self.hsz))

        for t in range(T):
            x_t = batch_seq[:, t].reshape(B, 1)
            prev = self.states[:, t, :]

            z = x_t @ self.W_in + prev @ self.W_h + self.b_h
            self.states[:, t + 1, :] = act_tanh(z)

        final_state = self.states[:, -1, :]
        logits = final_state @ self.W_out + self.b_out
        self.prob = softmax_fn(logits)

        return self.prob

    # Backpropagation Through Time (BPTT)
    def backward(self, batch_seq, y_true): # batch_seq: (B, T), y_true: (B, C)
        B, T = batch_seq.shape

        # output layer gradients
        glogit = (self.prob - y_true) / B
        h_T = self.states[:, -1, :]

        gW_out = h_T.T @ glogit
        gb_out = np.sum(glogit, axis=0, keepdims=True)

        # gradient flowing to last hidden state
        g_hidden = glogit @ self.W_out.T

        # recurrent weight grads
        gW_in = np.zeros_like(self.W_in)
        gW_h = np.zeros_like(self.W_h)
        gb_h = np.zeros_like(self.b_h)

        # BPTT loop
        for t in reversed(range(T)):
            h = self.states[:, t + 1, :]
            h_prev = self.states[:, t, :]
            x_t = batch_seq[:, t].reshape(B, 1)

            g_z = g_hidden * act_tanh_grad(h)

            gW_in += x_t.T @ g_z
            gW_h += h_prev.T @ g_z
            gb_h += np.sum(g_z, axis=0, keepdims=True)

            g_hidden = g_z @ self.W_h.T

        # update params
        self.W_out -= self.lr * gW_out
        self.b_out -= self.lr * gb_out

        self.W_in -= self.lr * gW_in
        self.W_h -= self.lr * gW_h
        self.b_h -= self.lr * gb_h

    def predict(self, batch_seq): # batch_seq: (B, T)
        return np.argmax(self.forward(batch_seq), axis=1) # predicted class labels for each sample


# TRAIN LOOP


model = RecurrentClassifier(hid_dim=20, lr=0.04) # initialize RNN model with 20 hidden units

epochs = 180 # number of epochs
bs = 32 # batch size
    
for ep in range(epochs): # training loop for each epoch
    order = np.random.permutation(len(X)) # shuffle data indices 
    X_s = X[order] # shuffle data
    y_s = y_oh[order] # shuffle labels

    for i in range(0, len(X), bs): # mini-batch training
        xb = X_s[i:i + bs]
        yb = y_s[i:i + bs]

        model.forward(xb)
        model.backward(xb, yb)

    if (ep + 1) % 20 == 0: # every 20 epochs, print loss and accuracy
        out = model.forward(X) # forward pass on full dataset
        L = nll_loss(y_oh, out) # calculate loss
        accuracy = np.mean(np.argmax(out, axis=1) == y) # calculate accuracy

        print(f"[Epoch {ep+1}] Loss={L:.5f} | Acc={accuracy:.3f}")