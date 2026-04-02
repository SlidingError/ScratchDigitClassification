import numpy as np

class DigitClassifier:
    def __init__(self, iterations=1000, learning_rate=0.01, batch_size=128):
        self.iterations = iterations
        self.lr = learning_rate
        self.batch_size = batch_size
        self.use_gpu = False
        self._init_backend()

    def _init_backend(self):
        """Initialize CuPy if available, fall back to NumPy"""
        try:
            import cupy as cp
            self.np = cp
            self.use_gpu = True
            print("Using GPU acceleration with CuPy")
        except ImportError:
            self.np = np
            print("CuPy not available, using NumPy (CPU)")

    def softmax(self, z):
        z = z - self.np.max(z, axis=1, keepdims=True)
        exp_z = self.np.exp(z)
        soft = exp_z / self.np.sum(exp_z, axis=1, keepdims=True)
        return soft

    def fit(self, X, y):
        
        X = self.np.asarray(X, dtype=self.np.float32)
        y = self.np.asarray(y, dtype=self.np.float32)

        N, in_features = X.shape
        hidden1 = 128
        hidden2 = 64
        out = 10

        # Initialize params with proper dtype
        self.w1 = self.np.random.randn(in_features, hidden1).astype(self.np.float32) * 0.01
        self.b1 = self.np.zeros((1, hidden1), dtype=self.np.float32)

        self.w2 = self.np.random.randn(hidden1, hidden2).astype(self.np.float32) * 0.01
        self.b2 = self.np.zeros((1, hidden2), dtype=self.np.float32)

        self.w3 = self.np.random.randn(hidden2, out).astype(self.np.float32) * 0.01
        self.b3 = self.np.zeros((1, out), dtype=self.np.float32)

        batch_size = self.batch_size
        num_batches = (N + batch_size - 1) // batch_size

        for epoch in range(self.iterations):
            # Shuffle ONCE with permutation indices (no expensive GPU operations)
            perm = self.np.random.permutation(N)
            X_shuffled = X[perm]
            y_shuffled = y[perm]

            for i in range(num_batches):
                start = i * batch_size
                end = min(start + batch_size, N)

                Xb = X_shuffled[start:end]
                yb = y_shuffled[start:end]
                B = Xb.shape[0]

                # Forward pass
                Z1 = Xb @ self.w1 + self.b1
                A1 = self.np.maximum(0, Z1)

                Z2 = A1 @ self.w2 + self.b2
                A2 = self.np.maximum(0, Z2)

                Z3 = A2 @ self.w3 + self.b3
                A3 = self.softmax(Z3)

                # Backward pass
                dZ3 = A3 - yb

                dW3 = (A2.T @ dZ3) / B
                db3 = self.np.sum(dZ3, axis=0, keepdims=True) / B

                dZ2 = (dZ3 @ self.w3.T) * (Z2 > 0)

                dW2 = (A1.T @ dZ2) / B
                db2 = self.np.sum(dZ2, axis=0, keepdims=True) / B

                dZ1 = (dZ2 @ self.w2.T) * (Z1 > 0)

                dW1 = (Xb.T @ dZ1) / B
                db1 = self.np.sum(dZ1, axis=0, keepdims=True) / B

                # Gradient descent
                self.w3 -= self.lr * dW3
                self.b3 -= self.lr * db3

                self.w2 -= self.lr * dW2
                self.b2 -= self.lr * db2

                self.w1 -= self.lr * dW1
                self.b1 -= self.lr * db1

    def predict(self, X):
        X = self.np.asarray(X, dtype=self.np.float32)
        Z1 = X @ self.w1 + self.b1
        A1 = self.np.maximum(0, Z1)

        Z2 = A1 @ self.w2 + self.b2
        A2 = self.np.maximum(0, Z2)

        Z3 = A2 @ self.w3 + self.b3
        A3 = self.softmax(Z3)
        return A3
