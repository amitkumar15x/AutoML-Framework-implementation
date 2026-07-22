import joblib
import pandas as pd

# 1. Load the single "frozen brain"
pipeline = joblib.load("backend/best_model.pkl")

# 2. Imagine getting a brand new, completely dirty raw CSV file
# (It can have missing values, unscaled numbers, and columns in the wrong order)
raw_new_data = pd.DataFrame([{
    "radius_mean": 17.99,
    "texture_mean": 10.38,
    "perimeter_mean": 122.8,
    "area_mean": np.nan,  # Missing value! The pipeline will auto-fill this
    "smoothness_mean": 0.1184,
    "unwanted_column_id": "999-XYZ"  # Extra column! The pipeline will auto-ignore this
}])

# 3. Predict! One line of code.
prediction = pipeline.predict(raw_new_data)
probability = pipeline.predict_proba(raw_new_data)

# 4. Output results
result = "Malignant" if prediction[0] == 1 else "Benign"
confidence = probability[0][prediction[0]] * 100

print(f"Prediction: {result} ({confidence:.2f}% Confidence)")