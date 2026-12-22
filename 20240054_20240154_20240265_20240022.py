# ============================================================
# Assignment #2 - Neural Network from scratch (Digits dataset)
# Member 1: data loading, cleaning, split, scaling, class skeleton
# Member 2: forward, calculate_loss, visualization
# Member 3: backward, evaluation
# Member 4: fit, predict, training, random prediction
# ============================================================

# ---------- Requirement 1: Choose an image dataset (Member 1) ----------
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits

digits = load_digits()

X = digits.data
y = digits.target

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Classes:", digits.target_names)

# ---------- Requirement 2: Data cleaning (Member 1) ----------
# check missing values and duplicates
df = pd.DataFrame(X, y)
print("Missing values:", df.isnull().sum().sum())
print("Duplicates:", df.duplicated().sum())

# ---------- Requirement 3: Split into train / validation / test (Member 1) ----------
from sklearn.model_selection import train_test_split

# 1st split: 70% training, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)

# 2nd split: 15% validation, 15% testing
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# ---------- Requirement 2: Data preprocessing - scaling (Member 1) ----------
from sklearn.preprocessing import StandardScaler

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_val = sc.transform(X_val)
X_test = sc.transform(X_test)


# ---------- Requirement 4: Neural network from scratch ----------
class NeuralNetwork:

    # (Member 1) layers sizes and weights initialization
    def __init__(self, input_size, hidden_layers, output_size, activation):
        self.activation = activation

        self.layers = [input_size] + hidden_layers + [output_size]

        self.weights = []
        self.biases = []

        for i in range(len(self.layers) - 1):
            fan_in = self.layers[i]
            fan_out = self.layers[i + 1]

            if i == len(self.layers) - 2:
                W = np.random.randn(fan_in, fan_out) * np.sqrt(1 / fan_in)
            elif activation == "relu":
                W = np.random.randn(fan_in, fan_out) * np.sqrt(2 / fan_in)
            else:
                W = np.random.randn(fan_in, fan_out) * np.sqrt(1 / fan_in)

            b = np.zeros((1, fan_out))

            self.weights.append(W)
            self.biases.append(b)


    # (Member 1) activation function chosen by the user (sigmoid or relu)
    def activate(self, z):
        if self.activation == "sigmoid":
            z = np.clip(z, -500, 500)
            return 1 / (1 + np.exp(-z))

        elif self.activation == "relu":
            return np.maximum(0, z)


    # (Member 1) derivative of the activation function
    def activate_derivative(self, z):
        if self.activation == "sigmoid":
            a = self.activate(z)
            return a * (1 - a)

        elif self.activation == "relu":
            return (z >= 0).astype(float)


    # (Member 1) softmax for the output layer
    def softmax(self, z):
        z = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)


    # (Member 2) feed forward
    def forward(self, X):
        self.a_values = [X]
        self.z_values = []

        A = X

        for i in range(len(self.weights)):
            Z = np.dot(A, self.weights[i]) + self.biases[i]
            self.z_values.append(Z)

            if i == len(self.weights) - 1:
                A = self.softmax(Z)
            else:
                A = self.activate(Z)

            self.a_values.append(A)

        return A


    # (Member 3) back-propagation
    def backward(self, y_true, learning_rate):

        m = len(y_true)

        y_one_hot = np.zeros((m, self.layers[-1]))
        y_one_hot[np.arange(m), y_true] = 1

        dZ = self.a_values[-1] - y_one_hot

        dW_values = []
        db_values = []

        for i in range(len(self.weights) - 1, -1, -1):

            dW = np.dot(self.a_values[i].T, dZ) / m
            db = np.sum(dZ, axis=0, keepdims=True) / m

            dW_values.insert(0, dW)
            db_values.insert(0, db)

            if i > 0:
                dA = np.dot(dZ, self.weights[i].T)
                dZ = dA * self.activate_derivative(self.z_values[i - 1])

        for i in range(len(self.weights)):
            self.weights[i] -= learning_rate * dW_values[i]
            self.biases[i] -= learning_rate * db_values[i]


    # ---------- Requirement 5: Correct loss function (Member 2) ----------
    # cross-entropy loss (used with softmax for multi-class)
    def calculate_loss(self, y_true, predictions):
        predictions = np.clip(predictions, 1e-12, 1.0)

        correct_predictions = predictions[np.arange(len(y_true)), y_true]

        loss = -np.mean(np.log(correct_predictions))

        return loss


    # (Member 4) training loop with mini-batches
    def fit(self, X, y, X_val, y_val, epochs=100, learning_rate=0.1, batch_size=32):
        for epoch in range(epochs):
            # shuffle the training data every epoch
            idx = np.random.permutation(len(X))

            for i in range(0, len(X), batch_size):
                batch = idx[i:i + batch_size]
                self.forward(X[batch])
                self.backward(y[batch], learning_rate)

            # print progress every 10 epochs
            if epoch % 10 == 0 or epoch == epochs - 1:
                train_loss = self.calculate_loss(y, self.forward(X))
                val_pred = self.forward(X_val)
                val_loss = self.calculate_loss(y_val, val_pred)
                val_acc = np.mean(np.argmax(val_pred, axis=1) == y_val)
                print(f"Epoch {epoch}: train loss {train_loss:.4f}, "
                      f"val loss {val_loss:.4f}, val acc {val_acc:.3f}")


    # ---------- Requirement 6: predict() function (Member 4) ----------
    # takes one test sample and prints its class
    def predict(self, sample):
        probs = self.forward(sample.reshape(1, -1))
        predicted_class = np.argmax(probs)
        print("Predicted class:", predicted_class)
        return predicted_class


# ---------- Requirement 4: hidden layers and activation as user input ----------

# ---------- Train the neural network (Member 4) ----------

hidden = [int(n) for n in input("Neurons per hidden layer (e.g. 32 16): ").split()]
act = input("Hidden activation (sigmoid/relu): ").strip().lower()

nn = NeuralNetwork(X_train.shape[1], hidden, len(digits.target_names), act)
nn.fit(X_train, y_train, X_val, y_val, epochs=100, learning_rate=0.1, batch_size=32)

# ---------- Evaluate the model using test data (Member 3) ----------
test_pred = np.argmax(nn.forward(X_test), axis=1)
print("Test accuracy:", np.mean(test_pred == y_test))

# ---------- Visualize the test image (Member 2) ----------
import matplotlib.pyplot as plt

#select random test image
index = np.random.randint(0, len(X_test))

#get the original image
image = sc.inverse_transform(X_test[index].reshape(1, -1)).reshape(8, 8)


plt.imshow(image, cmap='gray')
plt.title(f"Actual Label: {y_test[index]}")
plt.axis('off')
plt.show()

# ---------- Try a prediction on the same random test image (Member 4) ----------
nn.predict(X_test[index])
print("Actual class:", y_test[index])
