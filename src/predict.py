import joblib

# Load trained model & vectorizer
model = joblib.load("models/spam_classifier.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

def predict_message(message):
    # Transform the message
    msg_vector = vectorizer.transform([message])
    # Predict
    prediction = model.predict(msg_vector)[0]
    return "🚨 Spam" if prediction == 1 else "✅ Ham (Not Spam)"

if __name__ == "__main__":
    print("---- Email Spam Detection ----")
    while True:
        user_input = input("\nEnter a message (or type 'exit' to quit): ")
        if user_input.lower() == "exit":
            print("Exiting... 👋")
            break
        result = predict_message(user_input)
        print("Prediction:", result)
