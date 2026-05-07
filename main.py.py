import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# =========================
# LOAD DATASET
# =========================

# Dataset path
data = pd.read_csv("dataset/Phishing_Email.csv")

# =========================
# DISPLAY DATASET
# =========================

print("\n========== DATASET PREVIEW ==========\n")
print(data.head())

print("\n========== DATASET COLUMNS ==========\n")
print(data.columns)

# =========================
# REMOVE MISSING VALUES
# =========================

data = data.dropna()

# =========================
# RENAME COLUMNS
# =========================

# Adjust according to your dataset columns
data = data.rename(columns={
    'Email Text': 'text',
    'Email Type': 'label'
})

# =========================
# LABEL ENCODING
# =========================

# Convert labels into numbers
# Safe Email = 0
# Phishing Email = 1

data['label'] = data['label'].map({
    'Safe Email': 0,
    'Phishing Email': 1
})

# Remove invalid rows if any
data = data.dropna()

# =========================
# INPUT AND OUTPUT
# =========================

X = data['text']
y = data['label']

# =========================
# SPLIT DATASET
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# FEATURE EXTRACTION
# =========================

vectorizer = TfidfVectorizer()

X_train_features = vectorizer.fit_transform(X_train)
X_test_features = vectorizer.transform(X_test)

# =========================
# TRAIN MODEL
# =========================

model = MultinomialNB()

model.fit(X_train_features, y_train)

# =========================
# MAKE PREDICTIONS
# =========================

y_pred = model.predict(X_test_features)

# =========================
# MODEL ACCURACY
# =========================

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL ACCURACY ==========\n")
print("Accuracy:", accuracy)

# =========================
# CONFUSION MATRIX
# =========================

print("\n========== CONFUSION MATRIX ==========\n")
print(confusion_matrix(y_test, y_pred))

# =========================
# CLASSIFICATION REPORT
# =========================

print("\n========== CLASSIFICATION REPORT ==========\n")
print(classification_report(y_test, y_pred))

# =========================
# CUSTOM EMAIL TESTING
# =========================

print("\n========== EMAIL TESTING ==========\n")

while True:

    email = input("Enter Email Text (or type 'exit' to quit): ")

    if email.lower() == 'exit':
        print("\nExiting Program...")
        break

    # Convert input into vector
    input_data = [email]
    vectorized_input = vectorizer.transform(input_data)

    # Predict
    prediction = model.predict(vectorized_input)

    # Display Result
    if prediction[0] == 1:
        print("\nResult: Phishing Email Detected!\n")
    else:
        print("\nResult: Safe Email\n")