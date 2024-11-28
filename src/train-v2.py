import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import os

# Carregar os dados processados
data_path = '../data/processed_unicorns.csv'
data = pd.read_csv(data_path)

# Separar features (X) e variável alvo (y)
X = data.drop(columns=['Valuation ($B)'])
y = data['Valuation ($B)']

# Dividir os dados em conjuntos de treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Definir os parâmetros para busca em grade
param_grid = {
    'n_estimators': [100, 200, 500],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'max_features': ['auto', 'sqrt']
}

# Inicializar o modelo
rf = RandomForestRegressor(random_state=42)

# Configurar o GridSearchCV
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    n_jobs=-1,
    scoring='neg_mean_squared_error',
    verbose=2
)

# Treinar o modelo com busca de hiperparâmetros
grid_search.fit(X_train, y_train)

# Melhor modelo encontrado
best_model = grid_search.best_estimator_

# Fazer previsões no conjunto de teste
y_pred = best_model.predict(X_test)

# Avaliar o modelo
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Melhores hiperparâmetros: {grid_search.best_params_}")
print(f"Avaliação do Modelo:")
print(f"Mean Squared Error: {mse}")
print(f"Mean Absolute Error: {mae}")
print(f"R^2 Score: {r2}")

# Análise de importância das features
importances = best_model.feature_importances_
feature_names = X.columns
feature_importances = pd.Series(importances, index=feature_names).sort_values(ascending=False)

print("\nImportância das Features (Top 10):")
print(feature_importances.head(10))

# Treinar o modelo no conjunto completo
best_model.fit(X, y)

# Salvar o modelo treinado
model_output_dir = '../models/'
os.makedirs(model_output_dir, exist_ok=True)
model_path = os.path.join(model_output_dir, 'valuation_model.pkl')
joblib.dump(best_model, model_path)

print(f"\nModelo treinado salvo em {model_path}")
