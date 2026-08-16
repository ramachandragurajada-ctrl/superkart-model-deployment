# Import os so the backend service URL can be supplied through a Docker environment variable instead of being hard-coded.
import os
# Import Pandas so uploaded batch data and returned predictions can be combined into a downloadable table.
import pandas as pd
# Import requests so the Streamlit user interface can call the Flask REST API over HTTP.
import requests
# Import Streamlit so a browser-based interface can collect inputs and display prediction results.
import streamlit as st
# Configure a descriptive browser title and use a wide layout for the input form and batch results.
st.set_page_config(page_title="SuperKart Sales Forecast", layout="wide")
# Read the backend URL from Docker while providing the shared-network hostname as the default.
BACKEND_URL = os.getenv("BACKEND_URL", "http://backend:7860").rstrip("/")
# Build the online inference endpoint once so the form sends every single-record request to the same API route.
SINGLE_ENDPOINT = f"{BACKEND_URL}/v1/predict"
# Build the batch inference endpoint once so uploaded CSV data is sent to the correct Flask route.
BATCH_ENDPOINT = f"{BACKEND_URL}/v1/predictbatch"
# Display a clear application title so users immediately understand the purpose of the tool.
st.title("SuperKart Product-Store Sales Forecast")
# Give users a concise explanation of what the application predicts.
st.write("Estimate product-store sales from product and store attributes using the deployed machine-learning pipeline.")
# Separate online and batch workflows so each interaction remains simple and uncluttered.
single_tab, batch_tab = st.tabs(["Single Prediction", "Batch Prediction"])
# Start the online inference tab where one product-store scenario is entered manually.
with single_tab:
    # Add a section heading above the single-record input form.
    st.subheader("Enter product and store details")
    # Split the form into two columns so eleven input fields remain easy to scan on desktop screens.
    left_column, right_column = st.columns(2)
    # Place product-related fields in the left side of the form for logical grouping.
    with left_column:
        # Collect the raw product identifier because the pipeline itself extracts the two-letter prefix.
        product_id = st.text_input("Product ID", value="FD6114")
        # Collect product weight as a non-negative numeric value used directly by the model.
        product_weight = st.number_input("Product Weight", min_value=0.0, value=12.66, step=0.01)
        # Restrict sugar-content input to the standardized business categories used by the pipeline.
        product_sugar_content = st.selectbox("Product Sugar Content", ["Low Sugar", "Regular", "No Sugar"])
        # Collect the product display-area ratio using a sensible zero-to-one range.
        product_allocated_area = st.number_input("Product Allocated Area Ratio", min_value=0.0, max_value=1.0, value=0.056, step=0.001, format="%.3f")
        # Collect the detailed product type so the pipeline can derive its broader perishability category.
        product_type = st.selectbox("Product Type", ["Meat", "Snack Foods", "Hard Drinks", "Dairy", "Canned", "Soft Drinks", "Health and Hygiene", "Baking Goods", "Breads", "Breakfast", "Frozen Foods", "Fruits and Vegetables", "Household", "Seafood", "Starchy Foods", "Others"])
        # Collect maximum retail price because EDA and model importance show it is strongly predictive of sales.
        product_mrp = st.number_input("Product MRP", min_value=0.0, value=146.74, step=0.01)
    # Place store-related fields in the right side of the form for logical grouping.
    with right_column:
        # Collect the raw store identifier so the request matches the training-data schema even though redundant ID information is dropped inside the pipeline.
        store_id = st.selectbox("Store ID", ["OUT001", "OUT002", "OUT003", "OUT004"])
        # Collect establishment year so the pipeline can deterministically convert it into store age.
        store_establishment_year = st.number_input("Store Establishment Year", min_value=1900, max_value=2025, value=2009, step=1)
        # Collect store size using the categories found in the training data.
        store_size = st.selectbox("Store Size", ["High", "Medium", "Small"], index=1)
        # Collect city tier because location segment is an important predictive store characteristic.
        store_location_city_type = st.selectbox("Store Location City Type", ["Tier 1", "Tier 2", "Tier 3"], index=1)
        # Collect store format because average sales and model importance differ across formats.
        store_type = st.selectbox("Store Type", ["Departmental Store", "Supermarket Type1", "Supermarket Type2", "Food Mart"], index=2)
    # Assemble the raw fields into the exact JSON structure expected by the Flask single-prediction endpoint.
    request_payload = {"Product_Id": product_id, "Product_Weight": product_weight, "Product_Sugar_Content": product_sugar_content, "Product_Allocated_Area": product_allocated_area, "Product_Type": product_type, "Product_MRP": product_mrp, "Store_Id": store_id, "Store_Establishment_Year": int(store_establishment_year), "Store_Size": store_size, "Store_Location_City_Type": store_location_city_type, "Store_Type": store_type}
    # Send the request only after the user explicitly clicks the prediction button.
    if st.button("Predict Sales", type="primary"):
        # Protect the browser experience so network or API errors can be shown as readable messages instead of stopping the app.
        try:
            # Send the raw product-store record as JSON to the Flask backend with a finite network timeout.
            response = requests.post(SINGLE_ENDPOINT, json=request_payload, timeout=30)
            # Check for the successful HTTP status returned by the prediction endpoint.
            if response.status_code == 200:
                # Extract the numeric sales forecast from the backend JSON response.
                predicted_sales = response.json()["predicted_sales"]
                # Display the returned forecast prominently with two decimal places and thousands separators.
                st.success(f"Predicted Product-Store Sales Total: {predicted_sales:,.2f}")
            # Handle controlled client or server errors returned by the backend API.
            else:
                # Show the backend status and message so input or deployment problems can be diagnosed.
                st.error(f"API error {response.status_code}: {response.text}")
        # Catch connection, timeout, and other HTTP-client exceptions raised by the requests library.
        except requests.RequestException as error:
            # Tell the user that the prediction failed because the frontend could not communicate with the backend.
            st.error(f"Could not reach the backend API: {error}")
# Start the batch inference tab where many rows can be predicted from one CSV upload.
with batch_tab:
    # Add a clear heading above the batch-upload workflow.
    st.subheader("Upload a CSV for batch prediction")
    # Explain the expected batch schema so users do not manually engineer model features.
    st.write("The CSV should contain the original predictor columns used in SuperKart.csv; a target column is optional and will be ignored for inference.")
    # Accept only CSV files because the Flask batch endpoint reads tabular records with Pandas.
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    # Continue only after the user has selected a batch file.
    if uploaded_file is not None:
        # Read the uploaded file into bytes once so the same content can be previewed and sent to the backend.
        uploaded_bytes = uploaded_file.getvalue()
        # Parse the upload locally so users can confirm the rows and columns before requesting predictions.
        preview_data = pd.read_csv(uploaded_file)
        # Display the first twenty uploaded rows as a compact visual schema check.
        st.dataframe(preview_data.head(20), use_container_width=True)
        # Send the file to the backend only after the user confirms the batch request.
        if st.button("Run Batch Prediction", type="primary"):
            # Protect the batch workflow so API and connection failures can be displayed cleanly.
            try:
                # Package the uploaded bytes as multipart form data under the field name expected by Flask.
                file_payload = {"file": (uploaded_file.name, uploaded_bytes, "text/csv")}
                # Send the CSV file to the batch endpoint with a longer timeout suitable for multiple predictions.
                response = requests.post(BATCH_ENDPOINT, files=file_payload, timeout=120)
                # Check that the backend accepted the CSV and successfully generated all predictions.
                if response.status_code == 200:
                    # Extract the ordered prediction list returned by the Flask batch endpoint.
                    prediction_values = response.json()["predictions"]
                    # Copy the user's input rows so predictions can be appended without modifying the preview DataFrame unexpectedly.
                    results = preview_data.copy()
                    # Add one predicted sales value to each uploaded row in its original order.
                    results["Predicted_Product_Store_Sales_Total"] = prediction_values
                    # Confirm how many rows were processed successfully.
                    st.success(f"Batch prediction completed for {len(results):,} rows.")
                    # Display the first fifty prediction rows so users can inspect results immediately in the browser.
                    st.dataframe(results.head(50), use_container_width=True)
                    # Provide a downloadable CSV containing both original fields and model predictions for downstream planning.
                    st.download_button("Download Predictions CSV", data=results.to_csv(index=False).encode("utf-8"), file_name="superkart_batch_predictions.csv", mime="text/csv")
                # Handle controlled validation or backend errors returned for the uploaded batch file.
                else:
                    # Display the backend status and details so missing-column or data-format issues can be corrected.
                    st.error(f"API error {response.status_code}: {response.text}")
            # Catch connection, timeout, and other HTTP-client failures during batch inference.
            except requests.RequestException as error:
                # Report that the batch request failed because frontend-to-backend communication was unavailable.
                st.error(f"Could not reach the backend API: {error}")
