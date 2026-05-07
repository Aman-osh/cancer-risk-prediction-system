from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

# Load model and features
model = joblib.load("model.pkl")
features = joblib.load("features.pkl")

@app.route("/")
def home():
    return "Cancer Prediction API is running "

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    input_data = [data.get(feature, 0) for feature in features]

    prediction = model.predict([input_data])[0]

    probability = model.predict_proba([input_data])[0][1]

    return jsonify({
    "prediction": int(prediction),
    "probability": float(probability)
    })
if __name__ == "__main__":
    app.run(debug=True)