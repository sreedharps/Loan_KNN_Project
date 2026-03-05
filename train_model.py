import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import joblib

# Load dataset
data = pd.read_csv("loan_data_1000.csv")

# Features and target
X = data[['Income','CreditScore','LoanAmount','Experience']]
y = data['Approved']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

# Create KNN model
model = KNeighborsClassifier(n_neighbors=5)

# Train model
model.fit(X_train,y_train)

# Save model
joblib.dump(model,"knn_model.pkl")

print("Model trained and saved successfully")