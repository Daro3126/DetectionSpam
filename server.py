from flask import Flask, request, jsonify, render_template
import joblib

app = Flask(__name__)

# Charger le modèle et le vectorizer
model = joblib.load("models/spam_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("text")
    if not text:
        return jsonify({"error": "No text provided"})

    # Transformer le texte avec le vectorizer
    vect_text = vectorizer.transform([text])

    # Prédiction de la probabilité
    proba = model.predict_proba(vect_text)[0]
    spam_prob = float(proba[1])  # Probabilité que ce soit du spam
    label = "Spam" if spam_prob >= 0.5 else "Ham"

    return jsonify({
        "result": label,
        "probability": f"{spam_prob * 100:.2f}%"  
    })

if __name__ == "__main__":
    app.run(debug=True)
