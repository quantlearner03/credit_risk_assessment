import pandas as pd
from preprocess_data import preprocess_data
from load_data import load_csv
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

file_path = 'data/credit_risk_dataset.csv'
target_column = 'loan_status'

df = load_csv(file_path)
X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df, target_column)

model = KNeighborsClassifier(n_neighbors = 5) # Default n_neighbors is 5
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.2f}')
print('Classification Report:')
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot = True, fmt = 'd', cmap = 'Blues')