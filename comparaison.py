import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from models.logistic_numpy import LogisticRegressionNumpy
from models.logistic_sklearn import train_logistic_sklearn, evaluate_model
from models.logistic_torch import LogisticRegression as TorchLogReg
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, accuracy_score

# Chargement des données IMDb

df1 = pd.read_csv('data/imdb_train.csv')  
X_train_imdb = df1['text']
y_train_imdb = df1['label']

df2 = pd.read_csv('data/imdb_test.csv')  
X_test_imdb = df2['text']
y_test_imdb = df2['label']

# -------------------------
# Chargement des données Spam
# -------------------------
df_spam = pd.read_csv("data/spam.csv", sep="\t", names=["label", "text"], header=None)
df_spam["label"] = df_spam["label"].map({"ham": 0, "spam": 1})

X_train_spam, X_test_spam, y_train_spam, y_test_spam = train_test_split(
    df_spam["text"], df_spam["label"], test_size=0.2, random_state=42)


# Prétraitement des données avec TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)


# Vectorisation des données IMDb
X_train_imdb_vect = vectorizer.fit_transform(X_train_imdb)
X_test_imdb_vect = vectorizer.transform(X_test_imdb)

# Vectorisation des données Spam
X_train_spam_vect = vectorizer.fit_transform(X_train_spam)
X_test_spam_vect = vectorizer.transform(X_test_spam)

# ---------------------------------
# Comparaison des modèles sur IMDb
# ---------------------------------

print("==== Comparaison des modèles sur IMDb ====")

# 1. LogisticRegressionNumpy (NumPy)
print("==== Logistic Regression (NumPy) sur IMDb ====")
X_train_imdb_np = X_train_imdb_vect.toarray()
X_test_imdb_np = X_test_imdb_vect.toarray()
y_train_imdb_np = y_train_imdb.values
y_test_imdb_np = y_test_imdb.values

model_np_imdb = LogisticRegressionNumpy()
model_np_imdb.fit(X_train_imdb_np, y_train_imdb_np)
acc_np_imdb, report_np_imdb = model_np_imdb.evaluate(X_test_imdb_np, y_test_imdb_np)
print(f"Accuracy: {acc_np_imdb}")
print(report_np_imdb)

# 2. LogisticRegression (Scikit-learn) sur IMDb
print("==== Logistic Regression (Scikit-learn) sur IMDb ====")
model_sklearn_imdb = train_logistic_sklearn(X_train_imdb_vect, y_train_imdb)
acc_sk_imdb, report_sk_imdb = evaluate_model(model_sklearn_imdb, X_test_imdb_vect, y_test_imdb)
print(f"Accuracy: {acc_sk_imdb}")
print(report_sk_imdb)

# 3. LogisticRegression (PyTorch) sur IMDb
print("==== Logistic Regression (PyTorch) sur IMDb ====")

X_train_imdb_tensor = torch.tensor(X_train_imdb_vect.toarray(), dtype=torch.float32)
y_train_imdb_tensor = torch.tensor(y_train_imdb.values, dtype=torch.float32).view(-1, 1)

X_test_imdb_tensor = torch.tensor(X_test_imdb_vect.toarray(), dtype=torch.float32)
y_test_imdb_np = y_test_imdb.values

model_torch_imdb = TorchLogReg(input_dim=X_train_imdb_tensor.shape[1])
criterion = nn.BCELoss()
optimizer = optim.SGD(model_torch_imdb.parameters(), lr=0.01)

# Entraînement
for epoch in range(10):
    model_torch_imdb.train()
    optimizer.zero_grad()
    output = model_torch_imdb(X_train_imdb_tensor)
    loss = criterion(output, y_train_imdb_tensor)
    loss.backward()
    optimizer.step()

# Évaluation
model_torch_imdb.eval()
with torch.no_grad():
    output = model_torch_imdb(X_test_imdb_tensor)
    predictions = (output >= 0.5).int().view(-1).numpy()
    acc_torch_imdb = accuracy_score(y_test_imdb_np, predictions)
    report_torch_imdb = classification_report(y_test_imdb_np, predictions)

print(f"Accuracy: {acc_torch_imdb}")
print(report_torch_imdb)

# -------------------------------
# Comparaison des modèles sur Spam
# -------------------------------

print("==== Comparaison des modèles sur Spam ====")

# 1. LogisticRegressionNumpy (NumPy) sur Spam
print("==== Logistic Regression (NumPy) sur Spam ====")
X_train_spam_np = X_train_spam_vect.toarray()
X_test_spam_np = X_test_spam_vect.toarray()
y_train_spam_np = y_train_spam.values
y_test_spam_np = y_test_spam.values

model_np_spam = LogisticRegressionNumpy()
model_np_spam.fit(X_train_spam_np, y_train_spam_np)
acc_np_spam, report_np_spam = model_np_spam.evaluate(X_test_spam_np, y_test_spam_np)
print(f"Accuracy: {acc_np_spam}")
print(report_np_spam)

# 2. LogisticRegression (Scikit-learn) sur Spam
print("==== Logistic Regression (Scikit-learn) sur Spam ====")
model_sklearn_spam = train_logistic_sklearn(X_train_spam_vect, y_train_spam)
acc_sk_spam, report_sk_spam = evaluate_model(model_sklearn_spam, X_test_spam_vect, y_test_spam)
print(f"Accuracy: {acc_sk_spam}")
print(report_sk_spam)

# 3. LogisticRegression (PyTorch) sur Spam
print("==== Logistic Regression (PyTorch) sur Spam ====")

X_train_spam_tensor = torch.tensor(X_train_spam_vect.toarray(), dtype=torch.float32)
y_train_spam_tensor = torch.tensor(y_train_spam.values, dtype=torch.float32).view(-1, 1)

X_test_spam_tensor = torch.tensor(X_test_spam_vect.toarray(), dtype=torch.float32)
y_test_spam_np = y_test_spam.values

model_torch_spam = TorchLogReg(input_dim=X_train_spam_tensor.shape[1])
criterion = nn.BCELoss()
optimizer = optim.SGD(model_torch_spam.parameters(), lr=0.01)

# Entraînement
for epoch in range(10):
    model_torch_spam.train()
    optimizer.zero_grad()
    output = model_torch_spam(X_train_spam_tensor)
    loss = criterion(output, y_train_spam_tensor)
    loss.backward()
    optimizer.step()

# Évaluation
model_torch_spam.eval()
with torch.no_grad():
    output = model_torch_spam(X_test_spam_tensor)
    predictions = (output >= 0.5).int().view(-1).numpy()
    acc_torch_spam = accuracy_score(y_test_spam_np, predictions)
    report_torch_spam = classification_report(y_test_spam_np, predictions)

print(f"Accuracy: {acc_torch_spam}")
print(report_torch_spam)



# Sauvegarde modèle et vectorizer
joblib.dump(model_sklearn_spam, "models/spam_model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")
