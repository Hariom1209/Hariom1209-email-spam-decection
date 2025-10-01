from flask import Flask, request, jsonify, render_template
import joblib

app = Flask(__name__)

model = joblib.load("models/spam_model.joblib")
vectorizer = joblib.load("models/vectorizer.joblib")

@app.route("/")
def home():
    return render_template("index.html", label=None)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data["text"]

    features = vectorizer.transform([text])
    prediction = model.predict(features)[0]
    prob = model.predict_proba(features)[0][1]

    return jsonify({"label": int(prediction), "prob_spam": float(prob)})

@app.route("/predict_form", methods=["POST"])
def predict_form():
    text = request.form["text"]

    features = vectorizer.transform([text])
    prediction = model.predict(features)[0]
    prob = model.predict_proba(features)[0][1]

    return render_template("index.html", label=int(prediction), prob_spam=round(prob, 2))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
