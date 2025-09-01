# Micrograd: A Tiny Autograd Engine

A minimal implementation of automatic differentiation and neural networks from scratch, inspired by Andrej Karpathy's educational tutorial.

## What This Project Does

This project builds a complete neural network training system from the ground up to understand how modern deep learning frameworks like PyTorch work internally.

## Core Components

### Value Class
The heart of the system that wraps numbers and automatically tracks mathematical operations for gradient computation. Each `Value` object remembers:
- Its numerical value
- Which operations created it
- How to compute gradients backward through the computation graph

### Supported Operations
- Basic math: addition, multiplication, subtraction, division, powers
- Activation functions: tanh (hyperbolic tangent) and exponential
- Automatic gradient computation for all operations

### Neural Network Building Blocks

**Neuron**: A single processing unit with weights, bias, and tanh activation
**Layer**: Multiple neurons working in parallel
**MLP (Multi-Layer Perceptron)**: Complete neural network with multiple layers

### Training Process
1. **Forward Pass**: Run data through the network to get predictions
2. **Loss Calculation**: Compare predictions with actual targets using Mean Squared Error
3. **Backward Pass**: Automatically compute gradients using backpropagation
4. **Parameter Update**: Adjust weights and biases using gradient descent

## Key Features

### Automatic Differentiation
The system automatically computes gradients for any mathematical expression by building a computation graph and applying the chain rule backward through it.

### Visualization
Creates visual diagrams of computation graphs showing how data flows forward and gradients flow backward through mathematical operations.

### Training Example
The implementation trains on a simple 4-point dataset, successfully reducing loss from ~3.74 to ~0.046 over 20 training epochs.

### Validation
Results are compared against PyTorch to ensure the implementation is mathematically correct.
