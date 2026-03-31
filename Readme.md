# Blyss - Customer Behavior Analysis

## Setup

1. Create and activate the virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Docker

Build image:

```bash
docker build -t blyss-api .
```

Run container:

```bash
docker run --rm -p 8000:8000 blyss-api
```

Open:

```text
http://127.0.0.1:8000/
```

## Usage

### 1. Generate Dataset

Generates synthetic **interaction-level** data with multiple interactions per user (default: up to 12 interactions per user), with ~8% missing values injected.

```bash
python scripts/dataset_generation.py
```

### 2. Preprocess Dataset

Handles missing values and normalizes numerical features.

```bash
python scripts/data_preprocessing.py
```

**Missing value strategy:**
- `Booking_Frequency` - filled with median
- `Avg_Spending` - filled with mean
- `Last_Activity` - filled with most recent date
- `Preferred_Service` / `Review_Text` - rows with missing values are dropped

**Normalization:**
- `Booking_Frequency` and `Avg_Spending` are min-max normalized to [0, 1]

### 3. Customer Analysis (Notebook)

Sentiment analysis, K-Means clustering, insights, and PDF report generation.

```bash
jupyter notebook notebooks/customer_analysis.ipynb
```

### 4. Recommendation Model (Notebook)

Collaborative filtering recommendation model (user-based kNN over interaction matrix, cosine similarity) with model persistence.

```bash
jupyter notebook notebooks/recommendation_model.ipynb
```

### 5. NLP Chatbot (Notebook)

Intent-classification chatbot with multi-turn conversation flows for booking, cancellation, pricing, rescheduling, and recommendations.

```bash
jupyter notebook notebooks/chatbot.ipynb
```

Generated artifacts:
- `outputs/analysis/chatbot_intent_confusion_matrix.png`
- `outputs/models/chatbot_model.pkl`

### 6. API (`POST /recommend`, `POST /chatbot`)

Start API server:

```bash
uvicorn api:app --reload
```

Recommendation endpoint:

```bash
curl -X POST "http://127.0.0.1:8000/recommend" \
  -H "Content-Type: application/json" \
  -d '{"customer_id": 1002, "top_n": 5}'
```

Chatbot endpoint:

```bash
curl -X POST "http://127.0.0.1:8000/chatbot" \
  -H "Content-Type: application/json" \
  -d '{"message":"Can I reschedule my booking?","session_id":"u1","reset":true}'
```

Notes:
- `/recommend` automatically reloads `outputs/models/recommendation_model.pkl` when the model file is updated.
- `/chatbot` is session-aware via `session_id`.

## Project Structure

```
blyss/
  scripts/
    dataset_generation.py       # Generate synthetic interaction-level customer data
    data_preprocessing.py       # Clean and normalize data
    retrain_recommendation_model.py  # Alternate recommendation training script
  notebooks/
    customer_analysis.ipynb     # Sentiment, segmentation, insights, PDF report
    recommendation_model.ipynb  # Collaborative filtering recommendation model
    chatbot.ipynb               # NLP chatbot with multi-turn flows for all intents
  api.py                        # FastAPI app (/recommend, /chatbot)
  recommend.py                  # Recommendation inference service
  chatbot.py                    # ChatBot class + conversation state manager
  demo.py                       # CLI chatbot demo
  outputs/
    data/                       # Raw and cleaned CSVs
      customer_data.csv
      customer_data_cleaned.csv
    analysis/                   # Charts and visualizations
      sentiment_distribution.png
      cluster_selection.png
      cluster_visualization.png
      recommendation_confusion_matrix.png
      chatbot_intent_confusion_matrix.png
    reports/                    # Final reports
      customer_analysis.pdf
    models/                     # Trained model artifacts
      recommendation_model.pkl
      chatbot_model.pkl
  requirements.txt
```
