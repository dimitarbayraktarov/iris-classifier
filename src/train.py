#Imports

import os
import argparse
import joblib
import matplotlib.pyplot as plt
import sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay

#Argparse

parser = argparse.ArgumentParser(description="Train a Decision Tree on the Iris dataset")
parser.add_argument("--test_size", type=float, default=0.2, help="Proportion of test data")
parser.add_argument("--random_state", type=int, default=42, help="Random seed for reproducibility")
args = parser.parse_args()

#Outputs

os.makedirs("outputs", exist_ok=True)

#Loading data

iris = load_iris()
X = iris.data
y = iris.target

#Test/train split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Decision tree training

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

#Predictions

y_pred = model.predict(X_test)

#Evaluation

accuracy = accuracy_score(y_test, y_pred)
conma = sklearn.metrics.confusion_matrix(y_test, y_pred)

print(f"Accuracy: {accuracy:.2f}")
print(f"Confusion Matrix:\n{conma}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

#Save trained model to disk

joblib.dump(model, "../outputs/iris_model.joblib")

#Save confusion matrix as PNG

disp = ConfusionMatrixDisplay(confusion_matrix=conma, display_labels=iris.target_names)
fig, ax = plt.subplots(figsize=(6,6))
disp.plot(ax=ax, cmap=plt.cm.Blues)
plt.savefig("../outputs/confusion_matrix.png")
plt.close(fig)