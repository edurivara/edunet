# EduNet

**EduNet** is a Python-based neural network framework built entirely from scratch, without using any external neural network libraries. It is designed for educational purposes and simple neural network experiments, such as predicting XOR outputs.

This project allows you to understand the inner workings of neural networks, including forward propagation, layer connections, and activation functions, without the abstraction of frameworks like TensorFlow or PyTorch.

---

## Features

- **Custom Neural Network Implementation**  
  Build and train neural networks from scratch using Python only.

- **Network Class**  
  - Add layers dynamically.
  - Supports sequential forward propagation through multiple layers.

- **Layer Class**  
  - **Fully Connected Layer:** Linear layer without activation.
  - **Activation Layer:** Apply non-linear functions such as Sigmoid, ReLU, or Tanh.
  - **Fully Connected Layer with Activation:** Combines linear transformation and activation in one layer.

- **XOR Prediction Example**  
  Demonstrates how to train and predict a neural network on the classic XOR problem.

---

## Installation

No external dependencies are required. Just clone the repository:

```bash
git clone <repository_url>
cd edunet
```

---

## Usage

You can predict XOR outputs using the included script:

```bash
$ python edunet_predict_XOR.py
```

---

## Example Code

No external dependencies are required. Just clone the repository:

```bash
git clone <repository_url>
cd edunet
```

---

## Installation

No external dependencies are required. Just clone the repository:

```bash
from edunet import Network, Layer, Activation

# Define the network
net = Network()
net.add(Layer(2, 2))            # Fully connected layer: 2 inputs -> 2 neurons
net.add(Activation('sigmoid'))   # Sigmoid activation
net.add(Layer(2, 1))            # Fully connected layer: 2 neurons -> 1 output
net.add(Activation('sigmoid'))   # Sigmoid activation

# XOR dataset
X = [[0,0], [0,1], [1,0], [1,1]]
Y = [[0], [1], [1], [0]]

# Train the network
net.train(X, Y, epochs=10000, learning_rate=0.1)

# Predict
predictions = net.predict(X)
print(predictions)
```

---

## Network Architecture

```bash
Input Layer (2 neurons)
        │
        ▼
Fully Connected Layer (2 neurons)
        │
        ▼
Fully Connected Layer (2 neurons)
        │
        ▼
Sigmoid Activation
        │
        ▼
Fully Connected Layer (1 neuron)
        │
        ▼
Sigmoid Activation
        │
        ▼
     Output
```

---

## Learning & Backpropagation

EduNet implements a basic gradient descent learning algorithm. Backpropagation updates weights in fully connected layers to minimize the prediction error.

---

## Why EduNet?

- EduNet is ideal for:

- Learning how neural networks work internally

- Experimenting with small-scale neural networks

- Teaching neural network concepts without high-level frameworks

---

## Future Improvements

- Add support for more activation functions

- Include batch processing and vectorized operations for faster training

- Extend to multi-layered networks and more complex datasets

- Implement momentum and adaptive learning rate optimizers
