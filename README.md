# mini_autograd

> A minimal automatic differentiation engine built from scratch in Python  
> Demonstrates **computational graphs, backpropagation, and neural network training**.

This project implements scalar-based automatic differentiation, computational graph construction, and backpropagation from scratch in Python. It also includes a simple neural network module with a training example to demonstrate how gradients are computed.

The goal of this project is to help understand how **autograd systems in PyTorch work internally**.

# Introduction

A lightweight, educational **automatic differentiation engine built from scratch in Python**.

It mirrors the core ideas behind modern deep-learning frameworks:

- tensor operations  
- computational graphs  
- backpropagation  
- gradient based learning  

The goal is to keep the code **minimal, readable, and easy to understand**.

---

## 🚀 Features

- Scalar-based automatic differentiation
- Dynamic computation graph
- Reverse-mode autodiff (backpropagation)
- Operator overloading for mathematical expressions
- Gradient accumulation
- Support for common operations:
  - `+`
  - `-`
  - `*`
  - `/`
  - `**`
  - `tanh`
  - `exp`
- Pure Python implementation
- Easy to extend with new operators or activation functions

---

## 📁 Project Structure

```
📦 mini-autograd  
 ├── autograd.ipynb
 └── README.md
```

---

## 🧠 Core Concepts

### 1. Value / Tensor Object

Each number in the system stores:

- the computed value (`data`)
- the gradient (`grad`)
- the operation that created it
- references to previous nodes in the computation graph

This allows gradients to flow through the graph during backpropagation.

---

### 2. Building the Graph

Mathematical operations automatically build a **computational graph**.

```python
c = a * b
d = c + 3
out = d.tanh()
```

Each operation creates a node connected to previous values.

---

### 3. Backpropagation

Gradients are computed using reverse-mode autodiff.

```python
out.backward()
```

Gradients propagate **from output → inputs** using the **chain rule**.

---
## Autograd Flow

```mermaid
graph LR
Input --> Multiply
Weights --> Multiply
Multiply --> Add
Bias --> Add
Add --> Activation
Activation --> Loss
Loss --> Backprop
Backprop --> Update
```

## 📊 Computational Graph Example

Expression:

```
L = (a * b + c) * f
```

```mermaid
graph LR
A[a] --> E
B[b] --> E
E[a*b] --> D
C[c] --> D
D[e+c] --> L
F[f] --> L
```

This graph shows how values combine to produce the final output.

---

## ✨ Example Usage

```python
from engine import Value

x = Value(2.0)
w = Value(-3.0)
b = Value(1.0)

y = w * x + b
y.backward()

print(y.data)
print(x.grad)
print(w.grad)
print(b.grad)
```

This computes:

- the forward result (`y.data`)
- gradients for each variable

---

## 🧪 Example: mini MLP

```python
from engine import Value
import random

class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0)

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()

class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [
            [Neuron(sz[i]) for _ in range(sz[i+1])]
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = [n(x) for n in layer]
        return x
```

---

## Key Learning

This project demonstrates:

- How **automatic differentiation works**
- How **computational graphs store operations**
- How **gradients propagate using backpropagation**
- How **neural networks update weights using gradient descent**

---
### Training Example

```python
model = MLP(3, [4, 4, 1])

xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5]]
ys = [1.0, -1.0]

for _ in range(50):

    ypred = [model(x)[0] for x in xs]

    loss = sum((yp - yt)**2 for yp, yt in zip(ypred, ys))

    for p in model.layers:
        for n in p:
            for w in n.w:
                w.grad = 0
            n.b.grad = 0

    loss.backward()

    for p in model.layers:
        for n in p:
            for w in n.w:
                w.data -= 0.1 * w.grad
            n.b.data -= 0.1 * n.b.grad
```

Training process:

1. Forward pass  
2. Loss computation  
3. Backpropagation  
4. Weight update using gradients  

---

## 📌 Goals

- Understand how **automatic differentiation works**
- Learn how **computational graphs are built**
- Understand **backpropagation and gradient flow**
- Build a minimal **deep learning engine from scratch**

---

## 🛠️ Extending

Possible improvements:

- Add activation functions
  - ReLU
  - Sigmoid
  - Softmax
- Support 2D / ND tensors
- Add optimizers (SGD, Adam)
- Add graph visualization
- Add GPU acceleration

