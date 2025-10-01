# 📧 Email Spam Detection

A simple machine learning project to classify emails as **Spam** or **Ham (Not Spam)** using Python, Scikit-learn, and Flask.

---

## 🚀 Features
- Preprocessing and cleaning of email text
- Machine learning model training (Naive Bayes / Logistic Regression)
- Save & load trained model using `joblib`
- Web interface with Flask
- Bootstrap styling for input form
- Green/Red result display for predictions

---

## 📂 Project Structure
```
email-spam-detection/
│── data/
│   └── emails.csv
│── models/
│   ├── spam_model.joblib
│   ├── vectorizer.joblib
│── src/
│   ├── data_prep.py
│   ├── train.py
│   ├── predict.py
│── templates/
│   └── index.html
│── app.py
│── requirements.txt
│── README.md
```

---

## ⚙️ Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/email-spam-detection.git
   cd email-spam-detection
   ```

2. Create and activate virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate   # For Windows
   source venv/bin/activate  # For Linux/Mac
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🏋️ Training the Model
Run the training script:
```bash
python src/train.py
```
This will:
- Load data from `data/emails.csv`
- Train a spam detection model
- Save the trained model in the `models/` folder

---

## 🔮 Making Predictions
Run:
```bash
python src/predict.py
```
or start the Flask app:
```bash
python app.py
```
Then open in browser:  
👉 http://127.0.0.1:5000/

---

## 🖼️ Web Interface
- Enter your email text in the form
- Get instant classification:
  - 🟢 Green = Not Spam  
  - 🔴 Red = Spam  

---

## 🛠️ Requirements
- Python 3.8+
- Flask
- Scikit-learn
- Pandas
- Numpy

Install all using:
```bash
pip install -r requirements.txt
```

---

## ✨ Results
- Accuracy: ~98%
- Classification report included in `train.py`

---

## 📌 Author
Developed by **Hariom Kumar** 👨‍💻  
