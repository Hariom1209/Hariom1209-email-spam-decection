from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib
from data_prep import load_and_split

def train_and_evaluate():
    # Data load + split
    X_train, X_test, y_train, y_test, vectorizer = load_and_split()

    # Model बनाओ
    model = MultinomialNB()
    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    # Results print
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # Model और vectorizer save करो
    joblib.dump(model, "models/spam_classifier.pkl")
    joblib.dump(vectorizer, "models/vectorizer.pkl")
    print("✅ Model और Vectorizer save हो गए!")

if __name__ == "__main__":
    train_and_evaluate()