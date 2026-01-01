# Multi-Layer Perceptron with Backpropagation

A MATLAB implementation of a Multi-Layer Perceptron (MLP) neural network using incremental backpropagation algorithm.

## 📋 Overview

This project implements a **2-3-1 neural network** with:
- **2 input neurons** (x₁, x₂)
- **3 hidden neurons** (h₁, h₂, h₃) with sigmoid activation
- **1 output neuron** with linear activation
- **Sparse connections** from input to hidden layer
- **Direct skip connections** from input to output layer

## 🏗️ Network Architecture

```
Input Layer (2)  →  Hidden Layer (3)  →  Output Layer (1)
    x₁ ────────────→ h₁ ────────────────→
    │               │                      │
    ├──────────────→ h₂ ───────────────→  Out
    │               │                      │
    x₂ ────────────→ h₃ ────────────────→
    │                                      │
    └─────────────────────────────────────┘
```

### Connection Details
- **9 trainable weights** total:
  - Input to Hidden: w₁, w₃, w₄, w₆ (sparse connections)
  - Hidden to Output: w₇, w₈, w₉
  - Input to Output: w₂, w₅ (skip connections)

## 🔑 Key Features

- **Incremental Learning**: Weight updates after each training example
- **Sigmoid Activation**: Hidden layer uses sigmoid function σ(x) = 1/(1 + e⁻ˣ)
- **Linear Output**: Output layer uses identity activation
- **Detailed Logging**: Displays forward pass, backward pass, and weight updates for each iteration
- **Learning Rate**: η = 0.2

## 🚀 Getting Started

### Prerequisites
- MATLAB R2016b or later

### Running the Code

1. Clone this repository:
```bash
git clone https://github.com/YOUR_USERNAME/MLP_Implementation.git
cd MLP_Implementation
```

2. Open MATLAB and navigate to the project directory

3. Run the main script:
```matlab
mlp_backpropagation
```

## 📊 Output

The script will display for each training example:
- **Initial weights** before training
- **Forward pass**: Net inputs and outputs for all neurons
- **Backward pass**: Error gradients (betas) for all neurons
- **Weight updates**: Delta values and updated weights

## 🧮 Algorithm Details

### Forward Propagation
1. Set input values to input neurons
2. Calculate hidden layer outputs using sigmoid activation
3. Calculate output using linear activation

### Backward Propagation
1. Calculate error at output neuron: β_out = (target - output)
2. Propagate error backward to hidden layer
3. Apply sigmoid derivative: β_h = β_out × w × h(1-h)

### Weight Update
- Update rule: w_new = w_old + η × β × input
- Only update weights with existing connections (masked approach)

## 📁 Project Structure

```
MLP_Implementation/
├── mlp_backpropagation.m    # Main implementation script
├── README.md                # Project documentation
├── LICENSE                  # License file
└── .gitignore              # Git ignore rules
```

## 📖 Training Data

The implementation uses XOR-like training examples:
- Example 1: [0, 1] → 1
- Example 2: [1, 0] → 1

## 🎓 Educational Purpose

This implementation is designed for educational purposes to demonstrate:
- Neural network forward and backward propagation
- Gradient descent optimization
- Weight update mechanisms
- Sparse connectivity patterns
- Skip connections in neural networks

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Jinwei Feng**

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

## ⭐ Show Your Support

Give a ⭐️ if this project helped you understand backpropagation!

## 📚 References

- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. Nature, 323(6088), 533-536.
- Neural Networks and Deep Learning course materials
