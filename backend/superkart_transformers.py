# Write a reusable transformer module so the exact same feature-engineering logic is available when the serialized pipeline is loaded by the Flask backend.
# Import NumPy because np.where is used to build the broad product-type category efficiently.
import numpy as np
# Import scikit-learn base classes so this custom transformer behaves like a normal pipeline step.
from sklearn.base import BaseEstimator, TransformerMixin
# Define a scikit-learn-compatible transformer that converts raw SuperKart fields into model-ready engineered fields.
class SuperKartFeatureEngineer(BaseEstimator, TransformerMixin):
    # Store a fixed reference year so store age is calculated consistently during both training and deployment.
    def __init__(self, reference_year=2025):
        # Save the reference year as an estimator parameter so scikit-learn can clone and serialize the transformer correctly.
        self.reference_year = reference_year
    # Define fit even though this transformation does not learn statistics, because every pipeline transformer must provide this method.
    def fit(self, X, y=None):
        # Return the transformer unchanged because feature engineering here is deterministic and does not need to learn from the data.
        return self
    # Define how raw predictor rows are converted into the engineered feature table used by preprocessing and modeling.
    def transform(self, X):
        # Work on a copy so the original input DataFrame is never modified unexpectedly.
        transformed = X.copy()
        # Standardize the abbreviated sugar-content label so one business category is not split into two encoded columns.
        transformed["Product_Sugar_Content"] = transformed["Product_Sugar_Content"].replace({"reg": "Regular"})
        # Extract the first two characters because they carry compact product-family information while the full ID is unique.
        transformed["Product_Id_char"] = transformed["Product_Id"].astype(str).str[:2]
        # Convert establishment year into store age using the fixed project reference year.
        transformed["Store_Age_Years"] = self.reference_year - transformed["Store_Establishment_Year"]
        # Define product types treated as perishables so the sixteen detailed types can also be represented by a broader category.
        perishables = ["Dairy", "Meat", "Fruits and Vegetables", "Breakfast", "Breads", "Seafood"]
        # Create the broad product-type category used as an additional model feature.
        transformed["Product_Type_Category"] = np.where(transformed["Product_Type"].isin(perishables), "Perishables", "Non Perishables")
        # Remove raw identifier/redundant fields after their useful information has been captured in engineered features.
        transformed = transformed.drop(columns=["Product_Id", "Product_Type", "Store_Id", "Store_Establishment_Year"])
        # Return the engineered DataFrame so the next pipeline step can impute, scale, and encode it.
        return transformed
