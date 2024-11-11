import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

# Load the processed data
data_path = '../data/processed_unicorns.csv'
data = pd.read_csv(data_path)

# Separate features (X) and target variable (y)
X = data.drop(columns=['Valuation ($B)'])
y = data['Valuation ($B)']

# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the model
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Model Evaluation:\nMean Squared Error: {mse}\nR^2 Score: {r2}")

# Retrain the model on the full dataset
model.fit(X, y)

# Save the trained model
model_output_dir = '../models/'
os.makedirs(model_output_dir, exist_ok=True)
model_path = os.path.join(model_output_dir, 'valuation_model.pkl')
joblib.dump(model, model_path)

print(f"Trained model saved to {model_path}")
