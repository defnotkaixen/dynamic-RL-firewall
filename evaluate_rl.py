import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow import keras

# Load test data
X_test = np.load("X_test.npy")
y_test = np.load("y_test.npy")  # 0 = benign, 1 = attack

# Load trained model (don't try to restore loss/metrics)
model = keras.models.load_model("rl_firewall_policy.h5", compile=False)

# Predict Q-values for each sample
q_values = model.predict(X_test, batch_size=512, verbose=1)
actions = q_values.argmax(axis=1)  # 0 = ALLOW, 1 = DROP

# For metrics, treat action 0->benign, 1->attack
y_pred = actions

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=["Benign", "Attack"])

print(f"\nTest Accuracy: {acc*100:.2f}%")
print("\nConfusion Matrix (rows=true, cols=pred):")
print(cm)
print("\nClassification Report:")
print(report)
