"""
CodeAlpha Machine Learning Internship - Task 3: Handwritten Character Recognition
Dataset: MNIST (handwritten digits 0-9), loaded through Keras
Model: Convolutional Neural Network (CNN)

Run:  pip install tensorflow matplotlib scikit-learn
      python handwritten_recognition.py
(Works well on your own computer or Google Colab - MNIST downloads automatically.)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report)
from tensorflow import keras
from tensorflow.keras import layers

# 1. Load and preprocess
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = (x_train.astype("float32") / 255.0)[..., np.newaxis]   # (60000, 28, 28, 1)
x_test = (x_test.astype("float32") / 255.0)[..., np.newaxis]
print("Train:", x_train.shape, "Test:", x_test.shape)

# 2. CNN model
model = keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dropout(0.4),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

# 3. Train
history = model.fit(x_train, y_train, epochs=8, batch_size=128,
                    validation_split=0.1, verbose=2)

# 4. Evaluate
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest accuracy: {test_acc:.4f}")
y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
print(classification_report(y_test, y_pred))

# 5. Plots
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(history.history["accuracy"], label="train")
ax[0].plot(history.history["val_accuracy"], label="validation")
ax[0].set_title("Accuracy"); ax[0].set_xlabel("Epoch"); ax[0].legend()
ax[1].plot(history.history["loss"], label="train")
ax[1].plot(history.history["val_loss"], label="validation")
ax[1].set_title("Loss"); ax[1].set_xlabel("Epoch"); ax[1].legend()
plt.tight_layout()
plt.savefig("training_curves.png", dpi=150)
plt.close()

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues")
plt.title("Confusion Matrix - MNIST CNN")
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

# Sample predictions
fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
for i, a in enumerate(axes.ravel()):
    a.imshow(x_test[i].squeeze(), cmap="gray")
    a.set_title(f"pred {y_pred[i]} / true {y_test[i]}")
    a.axis("off")
plt.tight_layout()
plt.savefig("sample_predictions.png", dpi=150)
plt.close()

model.save("mnist_cnn.keras")
print("Saved plots and mnist_cnn.keras")
