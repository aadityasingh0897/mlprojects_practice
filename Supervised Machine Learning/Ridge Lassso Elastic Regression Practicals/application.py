import pickle
import os
from flask import Flask, request, render_template, flash

import numpy as np

application = Flask(__name__)
app = application
app.secret_key = "replace_this_with_a_secure_key"  # needed for flash messages

# --- Load models (adjust paths if you move files) ---
MODEL_PATH = r"C:\Users\singh\Documents\Data Science Projects\Practice\ML Projects\Ridge Lassso Elastic Regression Practicals"
ridge_model = pickle.load(open(os.path.join(MODEL_PATH, "ridge_model.pkl"), "rb"))
standard_scaler = pickle.load(open(os.path.join(MODEL_PATH, "scaler.pkl"), "rb"))

# The form field names must match these exactly
FEATURE_ORDER = ["Temperature", "RH", "Ws", "Rain", "FFMC", "DMC", "ISI", "Classes", "Region"]

@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    if request.method == "POST":
        try:
            # read form inputs and convert to floats
            values = []
            for feat in FEATURE_ORDER:
                raw = request.form.get(feat, "").strip()
                if raw == "":
                    raise ValueError(f"Missing value for {feat}")
                # convert to float
                val = float(raw)
                values.append(val)

            # prepare array for scaler and model
            X = np.array(values).reshape(1, -1)

            # scale inputs
            X_scaled = standard_scaler.transform(X)

            # predict
            pred = ridge_model.predict(X_scaled)[0]

            # format result
            pred_rounded = round(float(pred), 3)

            # render page with prediction_text available
            return render_template("home.html", prediction_text=f"The FWI prediction is {pred_rounded}")

        except ValueError as ve:
            flash(str(ve))
            return render_template("home.html", prediction_text=None)

        except Exception as e:
            # for debugging you can print(e) or log it
            flash("An error occurred while predicting. Check server logs for details.")
            return render_template("home.html", prediction_text=None)

    # GET request -> show form
    return render_template("home.html", prediction_text=None)


if __name__ == "__main__":
    # For local dev, you can set debug=True. Remove or set to False in production.
    app.run(host="0.0.0.0", port=5000, debug=True)
