from flask import Flask, request, render_template, jsonify
import pickle
import numpy as np

# Tell Flask to use current folder for HTML
app = Flask(__name__, template_folder=".")

# Load model and scaler
model = pickle.load(open("diabetes_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# ---------------- HOME PAGE ----------------
@app.route("/")
def home():
    return render_template("index.html")


# ---------------- FORM PREDICTION ----------------
@app.route("/predict_form", methods=["POST"])
def predict_form():
    try:
        # Get values from form
        values = [float(x) for x in request.form.values()]

        # Convert to numpy array
        data = np.array(values).reshape(1, -1)

        # Scale input
        data = scaler.transform(data)

        # Predict
        prediction = model.predict(data)[0]

        # Convert result
        result = "Diabetic" if prediction == 1 else "Not Diabetic"

        return render_template("index.html", prediction_text="Result: " + result)

    except Exception as e:
        return render_template("index.html", prediction_text="Error: " + str(e))


# ---------------- API (JSON) ----------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        values = np.array([[ 
            data["Pregnancies"],
            data["Glucose"],
            data["BloodPressure"],
            data["SkinThickness"],
            data["Insulin"],
            data["BMI"],
            data["DiabetesPedigreeFunction"],
            data["Age"]
        ]])

        values = scaler.transform(values)

        prediction = model.predict(values)[0]

        result = "Diabetic" if prediction == 1 else "Not Diabetic"

        return jsonify({
            "prediction": int(prediction),
            "result": result
        })

    except Exception as e:
        return jsonify({"error": str(e)})


# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True)