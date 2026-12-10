# 🔁 Customer Churn Prediction

A beginner-friendly, end-to-end Machine Learning project that predicts whether a customer is likely to leave (churn) a service — built with Python and scikit-learn.

---

## 📌 What is Customer Churn?

**Churn** means a customer stops using a product or service. For businesses like telecom, banking, or SaaS, losing customers is costly. This project builds a model that predicts churn early so businesses can take action to retain customers.

---

## 📁 Project Structure

```
Customer-Churn-Prediction/
│
├── data/
│   ├── raw/              # Original, unmodified dataset files
│   └── processed/        # Cleaned data ready for the ML model
│
├── notebooks/            # Jupyter notebooks for exploration and experiments
│
├── src/                  # Python scripts for each stage of the pipeline
│
├── models/               # Saved trained model files (.pkl / .joblib)
│
├── reports/
│   └── figures/          # Charts and plots saved during analysis
│
├── app/                  # Streamlit web app to demo the model
│
├── requirements.txt      # List of Python packages needed
├── .gitignore            # Files Git should not track
└── README.md             # Project documentation (this file)
```

---

## 🚀 Getting Started

### 1. Clone the project
```bash
git clone https://github.com/your-username/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Jupyter notebook
```bash
jupyter notebook
```

### 5. Launch the web app
```bash
streamlit run app/app.py
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core programming language |
| Pandas & NumPy | Data loading and manipulation |
| Matplotlib & Seaborn | Data visualization |
| Scikit-learn | Building and evaluating ML models |
| Joblib | Saving and loading trained models |
| Streamlit | Interactive web app for the model |
| Jupyter Notebook | Exploratory analysis and prototyping |

---

## 📊 Project Workflow

```
1. Load Raw Data
      ↓
2. Explore & Visualize (EDA)
      ↓
3. Clean & Preprocess Data
      ↓
4. Train ML Model
      ↓
5. Evaluate Model Performance
      ↓
6. Save Trained Model
      ↓
7. Deploy as Web App
```

---

## 👤 Author

Built by a beginner Python & ML learner.  
Feel free to fork, explore, and build on top of it!
## 🚀 Live Demo

You can access the deployed Customer Churn Prediction application here:

👉 [Click Here to View Live Project](https://customer-churn-yashika19.streamlit.app/)
