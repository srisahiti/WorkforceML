from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("workforce_model.pkl")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    employee = pd.DataFrame({
        "experience": [data["experience"]],
        "performanceScore": [data["performanceScore"]],
        "java": [data["java"]],
        "python": [data["python"]],
        "sql": [data["sql"]],
        "react": [data["react"]],
        "aws": [data["aws"]],
        "projectType": [data["projectType"]],
        "skillMatch": [data["skillMatch"]]
    })

    prediction = model.predict(employee)[0]
    probability = model.predict_proba(employee)[0][int(prediction)]

    return jsonify({
    "prediction": int(prediction),
    "suitable": bool(prediction == 1),
    "probability": round(float(probability) * 100, 2)
})


if __name__ == "__main__":
    app.run(port=5000)