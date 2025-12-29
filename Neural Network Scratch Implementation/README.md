This repository contains three educational implementations of fundamental neural network architectures — Artificial Neural Network (ANN), Convolutional Neural Network (CNN), and Recurrent Neural Network (RNN) — all built entirely from scratch using NumPy, without TensorFlow or PyTorch.

Each model includes step-by-step forward and backward passes, manual gradient computation, and custom training loops, making this repository ideal for learning how deep learning works under the hood.


📄 Project Files Overview

1️⃣ ANN.py — Artificial Neural Network (2D Classification)

This file implements a simple feed-forward neural network with one hidden layer, trained on a custom dataset of two ring-shaped clusters.

Key Features:
	•	Manual implementation of forward and backward propagation
	•	ReLU hidden activation + softmax output
	•	Cross-entropy loss
	•	Xavier weight initialization
	•	Mini-batch SGD training
	•	Demonstrates how ANNs learn nonlinear decision boundaries

2️⃣ CNN.py — Tiny Convolutional Neural Network

A minimal CNN built from scratch to classify small 8×8 synthetic images.
The dataset includes two classes: circular blob patterns and diagonal line patterns.

Key Features:
	•	Manual 3×3 convolution operation
	•	Backpropagation through convolution filters
	•	ReLU activation + flatten layer
	•	Fully connected output with softmax
	•	Shows how CNNs extract spatial features from images

3️⃣ RNN.py — Recurrent Neural Network (Sequence Classification)

A simple Elman RNN that reads binary sequences and predicts whether the number of 1s is even or odd (parity task).
This model demonstrates sequential memory and Backpropagation Through Time (BPTT).

Key Features:
	•	Custom RNN cell (tanh activation)
	•	Manual BPTT implementation
	•	Softmax classification
	•	Processes sequences step-by-step
	•	Great for understanding how RNNs store temporal information

🎯 Purpose of This Repository

This repository is designed to help learners:
	•	Understand core neural network concepts
	•	See how ANN, CNN, and RNN architectures differ internally
	•	Learn gradient descent and backpropagation manually
	•	Build intuition by working with small synthetic datasets
	•	Explore neural networks without relying on deep learning frameworks
