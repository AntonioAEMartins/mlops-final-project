import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import os
import logging
import traceback

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)  # Set to DEBUG for more detailed logs

# Create a console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)

# Define the logging format
formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
console_handler.setFormatter(formatter)

# Add the handler to the logger if not already added
if not logger.handlers:
    logger.addHandler(console_handler)

def main():
    logger.info("Starting training script.")
    try:
        # Load the processed data
        data_path = '../data/processed_unicorns.csv'
        logger.info(f"Loading processed data from {data_path}.")
        data = pd.read_csv(data_path)
        logger.info("Data loaded successfully.")

        # Separate features (X) and target variable (y)
        logger.info("Separating features and target variable.")
        X = data.drop(columns=['Valuation ($B)'])
        y = data['Valuation ($B)']
        logger.info(f"Features shape: {X.shape}, Target shape: {y.shape}")

        # Split the data into training and test sets
        logger.info("Splitting data into training and test sets.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        logger.info(f"Training set shape: {X_train.shape}, Test set shape: {X_test.shape}")

        # Initialize and train the model
        logger.info("Initializing RandomForestRegressor.")
        model = RandomForestRegressor(random_state=42)
        logger.info("Training the model.")
        model.fit(X_train, y_train)
        logger.info("Model training completed successfully.")

        # Make predictions on the test set
        logger.info("Making predictions on the test set.")
        y_pred = model.predict(X_test)
        logger.info("Predictions made successfully.")

        # Evaluate the model
        logger.info("Evaluating the model.")
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        logger.info(f"Model Evaluation:\nMean Squared Error: {mse}\nMean Absolute Error: {mae}\nR^2 Score: {r2}")

        # Hyperparameter tuning using GridSearchCV
        logger.info("Starting hyperparameter tuning with GridSearchCV.")
        param_grid = {
            'n_estimators': [100, 200, 500],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2],
            'max_features': ['auto', 'sqrt']
        }

        logger.info("Configuring GridSearchCV.")
        grid_search = GridSearchCV(
            estimator=RandomForestRegressor(random_state=42),
            param_grid=param_grid,
            cv=5,
            n_jobs=-1,
            scoring='neg_mean_squared_error',
            verbose=2
        )

        logger.info("Fitting GridSearchCV.")
        grid_search.fit(X_train, y_train)
        logger.info("GridSearchCV completed successfully.")

        # Best model found
        best_model = grid_search.best_estimator_
        logger.info(f"Best hyperparameters found: {grid_search.best_params_}")

        # Make predictions with the best model on the test set
        logger.info("Making predictions with the best model on the test set.")
        y_pred_best = best_model.predict(X_test)
        logger.info("Predictions with the best model made successfully.")

        # Evaluate the best model
        logger.info("Evaluating the best model.")
        mse_best = mean_squared_error(y_test, y_pred_best)
        mae_best = mean_absolute_error(y_test, y_pred_best)
        r2_best = r2_score(y_test, y_pred_best)
        logger.info(f"Best Model Evaluation:\nMean Squared Error: {mse_best}\nMean Absolute Error: {mae_best}\nR^2 Score: {r2_best}")

        # Analyze feature importances
        logger.info("Analyzing feature importances.")
        importances = best_model.feature_importances_
        feature_names = X.columns
        feature_importances = pd.Series(importances, index=feature_names).sort_values(ascending=False)
        logger.info("Top 10 Feature Importances:")
        logger.info(f"\n{feature_importances.head(10)}")

        # Retrain the best model on the full dataset
        logger.info("Retraining the best model on the full dataset.")
        best_model.fit(X, y)
        logger.info("Model retraining completed successfully.")

        # Save the trained model
        model_output_dir = '../models/'
        os.makedirs(model_output_dir, exist_ok=True)
        model_path = os.path.join(model_output_dir, 'valuation_model.pkl')
        joblib.dump(best_model, model_path)
        logger.info(f"Trained model saved to {model_path}")

    except Exception as e:
        # Log the exception with stack trace
        logger.error("An error occurred during the training process.")
        logger.error(f"Error: {e}")
        logger.error(traceback.format_exc())

if __name__ == "__main__":
    main()
