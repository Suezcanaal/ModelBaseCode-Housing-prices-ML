import pandas as pd
from sklearn.datasets import fetch_california_housing, make_regression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib
import numpy as np

#1 load te dataset

try:
    data = fetch_california_housing(download_if_missing=False)
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
    print("Using California housing dataset")
except:
    print("Dataset download failed. Using synthetic data instead.")
    X_synthetic, y = make_regression(n_samples=20640, n_features=8, noise=0.1, random_state=42)
    feature_names = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude']
    X = pd.DataFrame(X_synthetic, columns=feature_names)

#2 80 -20 (train - test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#3 train model 
# RandomForestRegressor is a powerful model that averages many decision trees
print("Training model.... this may take a moment.")
model = RandomForestRegressor(n_estimators=10, max_depth=10, random_state=42)
model.fit(X_train, y_train)

print("MOdel trained. Saving to 'housing_model.pkl'...")
joblib.dump(model, 'housing_model.pkl')

print("Model saved. Success")
