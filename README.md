# Feedforward Neural Network for Heart Failure Prediction

## Overview
A PyTorch multi-layer perceptron predicting heart failure from structured clinical features, built with the core activation functions and network components implemented from scratch rather than called directly from the library.

## What's implemented from scratch
- ReLU, sigmoid, and softmax activation functions (verified against `torch.relu`, `torch.sigmoid`, and `torch.nn.functional.softmax`)
- A single-layer network forward pass (weighted sum plus bias through sigmoid)

## Architecture
Three fully-connected layers on a 1473-dimensional input:

| Layer | Configuration | Activation | Output shape |
|---|---|---|---|
| fc1 | 1473 to 64 | ReLU | (batch, 64) |
| fc2 | 64 to 32 | ReLU | (batch, 32) |
| dropout | p = 0.5 | - | (batch, 32) |
| fc3 | 32 to 1 | Sigmoid | (batch, 1) |

## Training
- Loss: binary cross-entropy (`nn.BCELoss`)
- Optimizer: SGD, learning rate 0.01
- 100 epochs, batch size 32, data loaded via `TensorDataset`/`DataLoader` with shuffling
- Evaluated on accuracy, AUC, precision, recall, and F1 each epoch

## Data
Structured clinical features in SVMLight format, predicting a binary heart-failure outcome per patient.

## Why build activations from scratch
Calling `torch.nn.ReLU()` hides what the function actually does to the tensor. Implementing ReLU, sigmoid, and softmax directly, and verifying each against PyTorch's own implementation, builds the kind of mechanical understanding of a network's forward pass that's needed to debug a model that isn't training correctly rather than just accepting whatever a black-box layer produces.
