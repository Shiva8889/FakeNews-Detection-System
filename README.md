# 🕵️ Fake News Detection System

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/flask-2.0+-green.svg)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/sklearn-latest-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end Machine Learning web application that classifies news articles as **Fake** or **Real** using TF-IDF vectorization and Logistic Regression.

---

## 📂 Project Structure

```bash
fake-news-detection/
├── datasets/             # Local storage for CSV datasets
├── static/               # CSS and JS (Styling & Frontend logic)
├── templates/            # HTML templates (Flask)
├── utils/                # Helper modules (Preprocess, OCR, PDF reader)
├── uploads/              # Temporary storage for file processing
├── app.py                # Main Flask server
├── train_model.py        # Model training and evaluation script
├── model.pkl             # Trained Logistic Regression model
├── vectorizer.pkl        # Fitted TF-IDF Vectorizer
├── requirements.txt      # Project dependencies
└── README.md             # Documentation
```

---

## 🚀 Key Features

- **Multi-format Support**: Classify raw text, uploaded PDFs, or Image files (via OCR).
- **Batch Processing**: Upload a CSV file to classify multiple articles at once.
- **Dynamic UI**: Responsive dark/light mode with glassmorphism and real-time previews.
- **Transparency**: Provides prediction confidence scores and extracted text snippets.
- **Modular Design**: Separate preprocessing and utility logic for scalability.

---

## 🛠️ Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/Shiva8889/Fake_News_Detection.git
cd Fake_News_Detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Tesseract OCR Setup
For image classification, ensure [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) is installed on your system and its path is added to your environment variables.

### 4. Training the Model
If you need to retrain the model with fresh data:
- Place `Fake.csv` and `True.csv` in the `datasets/` folder.
- Run the training script:
```bash
python train_model.py
```

---

## 💻 Usage

### Starting the Server
```bash
python app.py
```
Visit `http://localhost:5000` in your browser.

### API Endpoints
- **POST `/predict`**: JSON `{ "text": "..." }` or multipart-form with a file (PDF/Img/CSV).
- **GET `/health`**: Check system status.
- **GET `/model-stats`**: View training accuracy and performance metrics.

---

## 🧪 Technologies behind the scenes

- **NLP**: NLTK for text preprocessing (tokenization, regex cleaning).
- **ML**: Scikit-Learn TF-IDF Vectorizer + Logistic Regression.
- **Extraction**: `pdfplumber` for PDF parsing, `pytesseract` for OCR.
- **Backend**: Flask (Python).
- **Frontend**: Vanilla JS, CSS3 (Glassmorphism), HTML5.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## ✨ Contributors

- **Shiva** ([@Shiva8889](https://github.com/Shiva8889))
