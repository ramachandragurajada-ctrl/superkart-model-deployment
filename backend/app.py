# Import Path so the model artifact can be referenced relative to this backend application file.
from pathlib import Path
# Import joblib so the complete serialized machine-learning pipeline can be loaded once when the API starts.
import joblib
# Import Pandas so JSON and uploaded CSV inputs can be converted into the tabular format expected by the pipeline.
import pandas as pd
# Import Flask tools for creating routes, reading requests, and returning JSON responses.
from flask import Flask, request, jsonify
# Import the custom transformer module so joblib can reconstruct the serialized feature-engineering pipeline.
from superkart_transformers import SuperKartFeatureEngineer
# Create the Flask application object that Gunicorn will serve inside the backend container.
superkart_api = Flask("SuperKart Sales Prediction API")
# Build an absolute path to the model artifact so loading works regardless of the container's current directory.
MODEL_PATH = Path(__file__).resolve().parent / "superkart_sales_pipeline_v1_0.joblib"
# Load the complete trained pipeline once at startup so every request can reuse it without expensive retraining.
model = joblib.load(MODEL_PATH)
# Define the exact raw predictor fields accepted by both online and batch inference.
REQUIRED_COLUMNS = ["Product_Id", "Product_Weight", "Product_Sugar_Content", "Product_Allocated_Area", "Product_Type", "Product_MRP", "Store_Id", "Store_Establishment_Year", "Store_Size", "Store_Location_City_Type", "Store_Type"]
# Define a small validation helper so single and batch requests use the same required-column rule.
def find_missing_columns(columns):
    # Return every required field that is absent so the client receives a precise error message.
    return [column for column in REQUIRED_COLUMNS if column not in columns]
# Register the root GET endpoint so users can quickly confirm that the backend service is reachable.
@superkart_api.get("/")
# Define the function that handles requests to the backend root URL.
def home():
    # Return a compact JSON description instead of an HTML page because this service is an API.
    return jsonify({"service": "SuperKart Sales Prediction API", "status": "ready"})
# Register a dedicated health endpoint that can be called after the container starts.
@superkart_api.get("/health")
# Define the health-check handler used for deployment verification.
def health():
    # Return HTTP 200 so container and Codespaces checks can confirm the API is running successfully.
    return jsonify({"status": "healthy"}), 200
# Register the online inference endpoint that accepts one product-store record as JSON.
@superkart_api.post("/v1/predict")
# Define the online prediction request handler.
def predict_sales():
    # Start protected request handling so malformed client input can return a clear error rather than crashing the API process.
    try:
        # Read the request body as JSON while avoiding an automatic Flask exception for malformed JSON.
        payload = request.get_json(silent=True)
        # Check that the client supplied one JSON object because online inference expects exactly one record.
        if not isinstance(payload, dict):
            # Return a client-error response when the JSON structure is incorrect.
            return jsonify({"error": "Request body must be a JSON object."}), 400
        # Compare the supplied JSON keys with the raw predictor schema expected by the serialized pipeline.
        missing_columns = find_missing_columns(payload.keys())
        # Check whether any mandatory predictor is absent from the request.
        if missing_columns:
            # Return the exact missing fields so the client can correct the request quickly.
            return jsonify({"error": "Missing required fields.", "missing_fields": missing_columns}), 400
        # Build a one-row DataFrame in the expected schema so the pipeline can process the request exactly like Training data.
        input_data = pd.DataFrame([{column: payload[column] for column in REQUIRED_COLUMNS}])
        # Run the full feature-engineering, preprocessing, and model pipeline and convert the NumPy result into a JSON-safe Python float.
        predicted_sales = float(model.predict(input_data)[0])
        # Return the prediction rounded to two decimal places with a successful HTTP status.
        return jsonify({"predicted_sales": round(predicted_sales, 2)}), 200
    # Catch common data-format errors caused by invalid client values or unexpected field access.
    except (ValueError, TypeError, KeyError) as error:
        # Return client-caused format problems as HTTP 400 responses with the original error text.
        return jsonify({"error": str(error)}), 400
    # Catch unexpected runtime problems so the API returns structured JSON rather than an unhandled server traceback to the client.
    except Exception as error:
        # Return HTTP 500 for unexpected backend failures while preserving a diagnostic detail for troubleshooting.
        return jsonify({"error": "Prediction failed.", "details": str(error)}), 500
# Register the batch inference endpoint that accepts many product-store records in one CSV upload.
@superkart_api.post("/v1/predictbatch")
# Define the batch prediction request handler.
def predict_sales_batch():
    # Start protected batch handling so file-format problems produce controlled API responses.
    try:
        # Check that the multipart request actually contains the CSV field expected by the endpoint.
        if "file" not in request.files:
            # Return a clear client error when the file upload is missing.
            return jsonify({"error": "A CSV file must be uploaded using the form field named 'file'."}), 400
        # Retrieve the uploaded file object so Pandas can read the CSV contents directly.
        uploaded_file = request.files["file"]
        # Parse the uploaded CSV into a DataFrame containing one row per requested prediction.
        batch_data = pd.read_csv(uploaded_file)
        # Check the uploaded CSV schema against the required raw predictor columns.
        missing_columns = find_missing_columns(batch_data.columns)
        # Test whether the uploaded file is missing any mandatory predictors.
        if missing_columns:
            # Return the missing column names so the batch file can be corrected.
            return jsonify({"error": "Uploaded CSV is missing required columns.", "missing_fields": missing_columns}), 400
        # Keep only the exact predictor columns so an optional target or other extra columns do not affect inference.
        model_input = batch_data[REQUIRED_COLUMNS].copy()
        # Run every uploaded row through the same serialized feature-engineering, preprocessing, and final estimator pipeline.
        predictions = model.predict(model_input)
        # Convert NumPy prediction values into rounded Python floats so Flask can serialize them safely as JSON.
        prediction_values = [round(float(value), 2) for value in predictions]
        # Return both record count and ordered prediction list so the frontend can reconstruct a downloadable results table.
        return jsonify({"count": len(prediction_values), "predictions": prediction_values}), 200
    # Catch the specific case where the uploaded CSV contains no readable rows or columns.
    except pd.errors.EmptyDataError:
        # Return a clear client error for an empty batch file.
        return jsonify({"error": "The uploaded CSV file is empty."}), 400
    # Catch common invalid-value or schema-related errors that originate from the uploaded data.
    except (ValueError, TypeError, KeyError) as error:
        # Return client-caused batch problems as HTTP 400 responses.
        return jsonify({"error": str(error)}), 400
    # Catch unexpected backend failures to keep the API response structured and the service process alive.
    except Exception as error:
        # Return HTTP 500 with a diagnostic detail when an unforeseen server problem occurs.
        return jsonify({"error": "Batch prediction failed.", "details": str(error)}), 500
# Check whether app.py is being run directly rather than imported by Gunicorn.
if __name__ == "__main__":
    # Start Flask on all interfaces and port 7860 so the service is reachable through Docker and GitHub Codespaces.
    superkart_api.run(host="0.0.0.0", port=7860, debug=False)
