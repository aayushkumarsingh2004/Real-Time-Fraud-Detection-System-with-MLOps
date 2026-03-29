# 🚀 Real-Time Fraud Detection System with MLOps

An end-to-end Machine Learning pipeline designed to detect fraudulent credit card transactions. This project demonstrates handling highly imbalanced data, experiment tracking, and containerized API deployment.

---

## 🛠️ Tech Stack

* **Machine Learning:** Python, XGBoost, Scikit-Learn, Pandas, SMOTE
* **MLOps / Tracking:** MLflow
* **Deployment:** FastAPI, Uvicorn, Docker

---

## 🧠 Project Highlights

* **Imbalanced Data Handling:**
  Used SMOTE (Synthetic Minority Over-sampling Technique) to handle extreme class imbalance (284,000 normal vs. 492 fraud cases).

* **Model Performance:**
  Achieved strong performance with high precision-recall balance (F1-score ~81%+).

* **Experiment Tracking:**
  Integrated MLflow to log parameters, metrics, and model artifacts.

* **API Deployment:**
  Built a REST API using FastAPI for real-time predictions.

* **Containerization:**
  Packaged the application using Docker for easy deployment and scalability.

---

## ⚙️ How to Run (Docker)

### 1. Clone the Repository

```bash
git clone https://github.com/aayushkumarsingh2004/Real-Time-Fraud-Detection-System-with-MLOps.git
cd Real-Time-Fraud-Detection-System-with-MLOps
```

### 2. Build Docker Image

```bash
docker build -t fraud-detection-app .
```

### 3. Run Container

```bash
docker run -p 8080:8080 fraud-detection-app
```

### 4. Access API

Open your browser and go to:

```
http://localhost:8080/docs
```

---

## 📂 Project Structure

```
├── train.py           # Model training & preprocessing
├── app.py             # FastAPI app for inference
├── Dockerfile         # Docker setup
├── requirements.txt   # Dependencies
├── mlruns/            # MLflow tracking data
├── .gitignore         # Ignored files
└── README.md          # Project documentation
```

---

## 📌 Notes

* Dataset is not included due to GitHub file size limits (>100MB).
* You can download it separately and place it inside a `data/` folder.

---

## 🙌 Author

**Aayush Kumar Singh**

---

## ⭐ If you like this project

Give it a ⭐ on GitHub — it really helps!
