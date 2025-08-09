# AI Travel Planner

An AI-powered travel planning chatbot that recommends top hotels and generates personalized itineraries based on your destination, trip duration, and budget.

---

## Features
- Hotel recommendations based on location and amenities
- Itinerary generation using GPT-3.5-Turbo
- Conversational interface to collect trip details
- Streamlit frontend for clean UI
- Works with offline hotel datasets (CSV from Kaggle or Google)

---

## Project Structure
AI Travel Planner project/
│
├── app.py                    # Main Streamlit app
├── recommender.py             # Hotel recommendation engine
├── itinerary_llm.py           # GPT-3.5 based itinerary generator
├── clean_kaggle_hotels.py     # Script to clean Kaggle dataset
│
├── data/
│   ├── raw/                   # Raw hotel dataset (CSV)
│   ├── processed/             # Cleaned dataset for the app
│
├── .venv/                     # Virtual environment (do not upload to GitHub)
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation

---

## Setup Instructions

### 1️⃣ Clone the Repository
```bash
git clone <repo-url>
cd "AI Travel Planner project"
```

### 2️⃣ Create Virtual Environment
```bash
python -m venv .venv
```

### 3️⃣ Activate Virtual Environment
- **Windows (PowerShell)**:
```bash
.\.venv\Scripts\Activate.ps1
```
- **Mac/Linux**:
```bash
source .venv/bin/activate
```

### 4️⃣ Install Requirements
```bash
pip install -r requirements.txt
```

---

## Running the App
```bash
streamlit run app.py
```

---

## Data
- Default dataset is stored in **`data/processed/clean_hotels.csv`**  
- Replace it with your own cleaned CSV if needed.

---

## How It Works
1. User enters **destination**, **trip duration**, and **budget** in a conversational flow.
2. The app searches for top hotels in the destination.
3. GPT-3.5 generates a custom itinerary.
4. User can refine results in conversation until satisfied.

---

## Example Conversation
```
Bot: Where would you like to travel?
User: Goa for 5 days
Bot: What's your budget for the trip?
User: ₹30,000
Bot: Great! Finding hotels in Goa within your budget...
Bot: Generated itinerary...
```

---

## Requirements
- Python 3.9+
- Streamlit
- scikit-learn
- Pandas
- OpenAI Python SDK

---

## License
MIT License

---

## Author
Aditya Sarda
