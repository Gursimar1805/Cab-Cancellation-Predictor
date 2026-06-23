# 🚕 Cab Cancellation Predictor

A Machine Learning-powered Streamlit application that predicts whether a cab booking is likely to be cancelled due to vehicle unavailability.

The system helps transportation companies and dispatch teams identify high-risk bookings before the trip begins, enabling proactive actions such as assigning backup vehicles, contacting customers, or optimizing fleet allocation.

### Live Demo

https://cab-cancellation-predictor-gmfeb2zynphcsygicqf866.streamlit.app/

---

## 📌 Project Overview

Cab booking cancellations can negatively impact customer satisfaction and operational efficiency. This project leverages historical booking data to predict cancellation risk using supervised machine learning techniques.

The application provides:

* Interactive data analysis dashboards
* Real-time cancellation prediction
* Model performance comparison
* Feature importance visualization
* Business insights from booking patterns

---

## 🎯 Problem Statement

Predict whether a confirmed cab booking will be cancelled due to car unavailability.

### Target Variable

* **1** → Booking Cancelled
* **0** → Booking Completed

The dataset is highly imbalanced, with cancellations representing only a small percentage of total bookings, making accuracy alone an unreliable evaluation metric.

---

## 📊 Dataset

**Dataset:** YourCabs (Bangalore)

Key attributes include:

* Booking creation time
* Travel date and time
* Pickup and drop coordinates
* Vehicle model
* Booking channel
* Trip type
* Customer booking behavior

Dataset Size:

* 43,431 bookings
* Historical booking records from Bangalore cab operations

---

## ⚙️ Machine Learning Pipeline

### Data Preprocessing

* Missing value handling
* Feature engineering
* Date and time transformations
* Lead time calculation
* Trip distance calculation using Haversine Formula
* Pickup zone risk encoding
* One-Hot Encoding of categorical features

### Handling Class Imbalance

* SMOTE (Synthetic Minority Oversampling Technique)

### Models Trained

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. AdaBoost Classifier
5. Gradient Boosting Classifier

### Model Selection

Models were evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC Score

The best-performing model was selected based primarily on F1 Score and ROC-AUC, ensuring strong performance on the minority cancellation class.

---

## 📈 Features Engineered

### Lead Time

Time difference between:

Booking Creation Time → Trip Start Time

### Trip Distance

Calculated using the Haversine Formula based on:

* Pickup Latitude/Longitude
* Drop Latitude/Longitude

### Temporal Features

* Day
* Month
* Weekday
* Weekend Indicator
* Time Session (Morning/Afternoon/Evening/Night)

### Pickup Zone Risk

Historical cancellation rate of pickup locations categorized into:

* Low Risk
* Medium Risk
* High Risk

---

## 🖥️ Application Pages

### Home

Overview of the project and business problem.

### Data Insights

Interactive visualizations showing:

* Cancellation rate by booking channel
* Trip type analysis
* Hourly cancellation trends
* Weekly booking patterns
* Pickup zone risk distribution

### Prediction Dashboard

Users can enter booking details and receive:

* Cancellation Probability
* Risk Classification
* Prediction Result

### Model Performance

Displays:

* Comparison of all trained models
* Confusion Matrix
* Feature Importance
* Evaluation Metrics

### About

Project architecture, methodology, and deployment details.

---

## 🛠️ Tech Stack

### Programming Language

* Python

### Machine Learning

* Scikit-Learn
* Imbalanced-Learn (SMOTE)

### Data Analysis

* Pandas
* NumPy

### Visualization

* Plotly
* Matplotlib
* Seaborn

### Deployment

* Streamlit
* Streamlit Community Cloud

---

## 📂 Project Structure

```text
Cab-Cancellation-Predictor/
│
├── app.py
├── preprocessing.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── data/
│   └── YourCabs.csv
│
├── models/
│   ├── best_model.pkl
│   ├── artifacts.pkl
│   └── metrics.json
│
└── .streamlit/
    └── config.toml
```

---

## 🚀 Run Locally

### Clone Repository

```bash
git clone <repository-url>
cd Cab-Cancellation-Predictor
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Train Models (Optional)

```bash
python train_model.py
```

### Launch Application

```bash
streamlit run app.py
```

---

## ☁️ Deployment

The application is deployed using Streamlit Community Cloud and can be accessed directly through the live demo link.

---

## 📚 Skills Demonstrated

* Machine Learning
* Classification Models
* Feature Engineering
* Imbalanced Data Handling
* Model Evaluation
* Exploratory Data Analysis
* Data Visualization
* Streamlit Deployment
* Python Development

---

## 👨‍💻 Author

**Gursimar Singh Kohli**

B.Tech CSE (Artificial Intelligence & Machine Learning)

Machine Learning & Data Science Enthusiast
