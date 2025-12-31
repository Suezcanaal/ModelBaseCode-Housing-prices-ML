# Model Explainability Microservice (SHAP + FastAPI + Azure)

This project hosts a Machine Learning model (Random Forest) that predicts California Housing prices and provides **SHAP (SHapley Additive exPlanations)** values to explain *why* a prediction was made.

## Tech Stack
* **Python 3.9**
* **Machine Learning:** Scikit-Learn, Joblib
* **Explainability:** SHAP
* **API:** FastAPI, Uvicorn
* **Deployment:** Docker, Azure Container Instances (ACI)

## Project Structure
* `train_model.py`: Scripts to train the Random Forest model and save it as `housing_model.pkl`.
* `main.py`: The FastAPI application handling predictions and explanations.
* `Dockerfile`: Configuration to containerize the application.

## Deployment

**Live Demo:** [http://shap-demo-maritest1.eastus.azurecontainer.io/docs](http://shap-demo-maritest1.eastus.azurecontainer.io/docs)

## How to Run Locally
1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
2.  **Train Model:**
    ```bash
    python train_model.py
    ```
3.  **Run API:**
    ```bash
    uvicorn main:app --reload
    ```
    Access docs at: `http://localhost:8000/docs`

## API Usage
**Endpoint:** `POST /predict`

**Sample Request:**
```json
{
  "MedInc": 3.5,
  "HouseAge": 25.0,
  "AveRooms": 5.0,
  "AveBedrms": 1.1,
  "Population": 1200.0,
  "AveOccup": 3.0,
  "Latitude": 34.2,
  "Longitude": -118.4
}