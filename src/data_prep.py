import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from nltk.corpus import stopwords

def load_and_split(csv_path="data/emails.csv"):
    # Kaggle spam dataset read करो (utf-8 error से बचने के लिए latin-1 encoding)
    df = pd.read_csv(csv_path, encoding="latin-1", on_bad_lines="skip")

    # Columns को rename करो ताकि code compatible रहे
    df = df.rename(columns={"v1": "label", "v2": "text"})

    # सिर्फ जरूरी columns रखो
    df = df[["label", "text"]]

    # खाली values हटा दो
    df = df.dropna(subset=["text", "label"])

    # Features और labels
    X = df["text"]
    y = df["label"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Text vectorizer
    vectorizer = CountVectorizer(stop_words=stopwords.words("english"))
    X_train = vectorizer.fit_transform(X_train)
    X_test = vectorizer.transform(X_test)

    return X_train, X_test, y_train, y_test, vectorizer

