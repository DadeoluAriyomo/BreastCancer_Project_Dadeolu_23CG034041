from flask import Flask, render_template, request
import numpy as np
import joblib
import os
import sys

app = Flask(__name__)

MODEL_PATH = "model/breast_cancer_model.pkl"

# Enhanced error handling for model loading
model = None
scaler = None

if not os.path.exists(MODEL_PATH):
    print(f"ERROR: Model file not found at {MODEL_PATH}", file=sys.stderr)
    print("Please ensure the model file exists before running the application.", file=sys.stderr)
else:
    try:
        loaded_data = joblib.load(MODEL_PATH)
        
        # Validate loaded data structure
        if isinstance(loaded_data, tuple) and len(loaded_data) == 2:
            model, scaler = loaded_data
            print(f"✓ Model and scaler loaded successfully from {MODEL_PATH}")
        else:
            print(f"ERROR: Invalid model file format. Expected tuple of (model, scaler).", file=sys.stderr)
            
    except Exception as e:
        print(f"ERROR: Failed to load model file: {e}", file=sys.stderr)
        print("The model file may be corrupted or incompatible.", file=sys.stderr)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    if request.method == "POST":
        # Check if model is available
        if model is None or scaler is None:
            error = "⚠️ Model not available. Please contact the administrator."
            return render_template("index.html", prediction=prediction, error=error)
        
        try:
            # Parse and validate inputs
            features = []
            feature_names = ["radius", "texture", "perimeter", "area", "concavity"]
            
            for feature_name in feature_names:
                value_str = request.form.get(feature_name, "").strip()
                if not value_str:
                    raise ValueError(f"Missing value for {feature_name}")
                
                value = float(value_str)
                
                # Basic validation for reasonable values
                if value < 0:
                    raise ValueError(f"{feature_name} cannot be negative")
                if not np.isfinite(value):
                    raise ValueError(f"{feature_name} must be a finite number")
                    
                features.append(value)

            # Make prediction
            scaled = scaler.transform([features])
            result = model.predict(scaled)[0]

            prediction = "Malignant 🔴" if result == 0 else "Benign 🟢"

        except ValueError as e:
            error = f"⚠️ Invalid input: {str(e)}"
        except Exception as e:
            error = "⚠️ An error occurred during prediction. Please check your inputs and try again."
            print(f"Prediction error: {e}", file=sys.stderr)

    return render_template("index.html", prediction=prediction, error=error)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
