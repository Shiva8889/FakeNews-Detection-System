# News Detector

AI-powered fake news detection system using TF-IDF vectorization and Logistic Regression.

## Features

- User authentication with registration and login
- Multi-format input: text, PDF, images (OCR), and CSV batch processing
- Prediction history tracking per user
- Real-time confidence scores
- Dark/light mode interface
- File-based logging with rotation
- 99.32% model accuracy on 44,000+ articles

## Project Structure

```
├── app.py                  # Flask entry point
├── requirements.txt        # Python dependencies
├── src/                    # Application source code
│   ├── auth.py             # Authentication routes
│   ├── models.py           # Database models
│   └── utils/              # Text processing, PDF reader, OCR, CSV parser
├── ml/                     # Machine learning
│   ├── train_model.py      # Model training script
│   ├── model.pkl           # Trained Logistic Regression model
│   ├── vectorizer.pkl      # TF-IDF vectorizer
│   └── model_stats.json    # Training metrics
├── web/                    # Frontend
│   ├── static/             # CSS and JavaScript
│   └── templates/          # HTML templates
├── instance/               # SQLite database
├── logs/                   # Application logs
├── uploads/                # Temporary file uploads
└── datasets/               # Training datasets
```

## Installation

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Tesseract OCR (optional)

Required for image-based news detection. Download from [UB-Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and add to your system PATH.

### 3. Train the model (optional)

Pre-trained model files are included. To retrain:

```bash
python ml/train_model.py
```

## Usage

### Start the server

```bash
python app.py
```

Visit `http://localhost:5000` in your browser.

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/auth/register` | Register a new user |
| POST | `/auth/login` | User login |
| POST | `/auth/logout` | User logout |
| GET | `/auth/profile` | User profile and prediction history |
| POST | `/predict` | Classify text or upload a file |
| POST | `/predict-csv` | Batch classify CSV articles |
| GET | `/health` | System health check |
| GET | `/model-stats` | Model performance metrics |

### Predict Endpoint

**Text input:**
```json
POST /predict
{ "text": "Your news article text here..." }
```

**File upload:**
```
POST /predict
Content-Type: multipart/form-data
file: <PDF, JPG, PNG, or CSV>
```

**Response:**
```json
{
  "prediction": "Fake",
  "confidence": 0.94,
  "extracted_text": "..."
}
```

## Tech Stack

- **Backend:** Flask, Flask-Login, Flask-SQLAlchemy
- **ML:** scikit-learn (TF-IDF + Logistic Regression)
- **Database:** SQLite
- **Frontend:** Vanilla HTML5, CSS3, JavaScript
- **Document Processing:** pdfplumber, PyPDF2, pytesseract, Pillow

## License

MIT
