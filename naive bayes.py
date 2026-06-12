# Import libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, BernoulliNB, MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler
import pandas as pd

# Load iris dataset
iris = load_iris()

# Independent variables
X = iris.data

# Dependent variable
y = iris.target

# Train Test Split (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Gaussian Naive Bayes
# -----------------------------
gnb = GaussianNB()

# Train model
gnb.fit(X_train, y_train)

# Prediction
y_pred_g = gnb.predict(X_test)

# Accuracy
acc_g = accuracy_score(y_test, y_pred_g)

print("GaussianNB Accuracy:", acc_g)

# -----------------------------
# Bernoulli Naive Bayes
# -----------------------------

# Convert numerical data into binary
X_binary = (X > X.mean()).astype(int)

X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(
    X_binary, y, test_size=0.2, random_state=42
)

bnb = BernoulliNB()

# Train model
bnb.fit(X_train_b, y_train_b)

# Prediction
y_pred_b = bnb.predict(X_test_b)

# Accuracy
acc_b = accuracy_score(y_test_b, y_pred_b)

print("BernoulliNB Accuracy:", acc_b)

# -----------------------------
# Multinomial Naive Bayes
# -----------------------------

# MultinomialNB requires positive values
scaler = MinMaxScaler()

X_scaled = scaler.fit_transform(X)

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

mnb = MultinomialNB()

# Train model
mnb.fit(X_train_m, y_train_m)

# Prediction
y_pred_m = mnb.predict(X_test_m)

# Accuracy
acc_m = accuracy_score(y_test_m, y_pred_m)

print("MultinomialNB Accuracy:", acc_m)