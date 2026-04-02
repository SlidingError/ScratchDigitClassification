from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from DigitClassifier import DigitClassifier
import numpy as np
import time

# Verify GPU is available
try:
    import cupy as cp
    print(f"GPU Available: {cp.cuda.Device()}")
    print(f"GPU Memory: {cp.cuda.runtime.getDeviceCount()} device(s)")
except ImportError:
    print("Warning: CuPy not available, using CPU")

print("Fetching and Preprocessing:")
start = time.time()
mnist = fetch_openml('mnist_784', version=1, as_frame=False)
X = mnist['data'] / 255.0
y = mnist['target'].astype(int)

def one_hot(y):
    out = np.zeros((y.size, 10))
    out[np.arange(y.size), y] = 1
    return out

y = one_hot(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Keep on CPU until ready for training
X_train = cp.asarray(X_train, dtype=np.float32)
y_train = cp.asarray(y_train, dtype=np.float32)
X_test = cp.asarray(X_test, dtype=np.float32)
y_test = cp.asarray(y_test, dtype=np.float32)

print(f"Data Prep Time: {time.time() - start:.2f}s")

print("Training:")
start = time.time()
model = DigitClassifier(iterations=10, learning_rate=0.1, batch_size=256)
model.fit(X_train, y_train)

preds = cp.argmax(model.predict(X_test), axis=1)
true = cp.argmax(y_test, axis=1)
accuracy = cp.mean(preds == true)

train_time = time.time() - start
print(f"Training time: {train_time:.2f}s")
print(f"Accuracy: {accuracy:.4f}")
