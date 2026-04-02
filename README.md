# Digit Classification

A fast neural network classifier for handwritten digit recognition using the MNIST dataset with optional GPU acceleration.

## Features

- 3-layer neural network (128 -> 64 -> 10 hidden units)
- GPU acceleration with CuPy (CPU fallback available)
- Batch gradient descent training
- ReLU activation with softmax output

## Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

For GPU acceleration, install CuPy with your CUDA version:
```bash
pip install cupy-cuda11x  # Replace 11x with your CUDA version (11x, 12x, etc.)
```

## Usage

Run the training and evaluation script:
```bash
python accelerated_test_digits_optimized.py
```

The script will:
- Download MNIST dataset (70,000 images)
- Preprocess and split into train/test sets
- Train the model for 10 epochs
- Report accuracy on test set

## Performance

- Training time (GPU): 10-50 seconds depending on GPU model
  - RTX 5060: ~5-8 seconds
  - RTX 4060: ~15-20 seconds
  - Older/budget GPUs: ~30-50 seconds
- Training time (CPU): ~2-3 minutes
- Accuracy: ~95% on test set

## Architecture

```
Input (784) -> ReLU (128) -> ReLU (64) -> Softmax (10)
```

## Files

- `DigitClassifier.py`: Neural network implementation
- `accelerated_test_digits_optimized.py`: Training and evaluation script
