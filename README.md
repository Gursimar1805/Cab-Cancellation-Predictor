# 🚕 YourCabs — Cancellation Risk Console

A Streamlit web app that predicts whether a new cab booking is likely to be
**cancelled due to car unavailability**, so the dispatch team can act before the
trip — pre-assign a backup driver, double-confirm with the rider, or hold a car.

Built on the **YourCabs (Bangalore)** dataset of 43,431 bookings (2013–2014),
where ~7.2% of confirmed bookings end in cancellation.

---

## ✨ What's inside

| Page | What it does |
|------|--------------|
| **Overview** | The business problem, headline metrics, and the strongest early signals. |
| **Data Insights** | Interactive EDA — cancellation rate by channel, trip type, hour, weekday, lead time, plus a pickup-zone risk map. |
| **Live Prediction** | Enter a booking → get a cancellation probability, a dispatch verdict, and the factors driving the score. |
| **Model Performance** | Leaderboard of 5 models, the "accuracy trap" explained, confusion matrix, and feature importance. |
| **About** | The pipeline, design notes, and deploy steps. |

---

## 🧠 The model

Five classifiers were trained on **SMOTE-balanced** data and evaluated on a
held-out 20% test set: Logistic Regression, Decision Tree, Random Forest,
AdaBoost, and Gradient Boosting. The winner is selected on **F1** (tie-broken by
**ROC-AUC**) — not raw accuracy, because with a 7% cancellation rate a model can
look 93% "accurate" by simply never predicting a cancellation.

Feature engineering (in `preprocessing.py`):
- **Haversine trip distance** from pickup/drop coordinates
- **Lead time** = minutes between booking creation and trip start
- **Calendar features** (day, month, weekday/weekend, day-session) for both timestamps
- **Pickup-zone risk** — each zone's historical cancellation rate, target-encoded
  on the training split only (no leakage), bucketed Low / Medium / High
- One-hot encoding → **53 model features**

> The same `preprocessing.py` is used for training **and** serving, so a booking
> entered in the UI is transformed exactly as the model was trained — eliminating
> train/serve skew.

---

## 📁 Project structure

```
cab_cancellation_app/
├── app.py              # Streamlit application (UI + dashboards + predictor)
├── preprocessing.py    # Shared feature engineering (train + serve)
├── train_model.py      # Trains models, saves artifacts + metrics
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml     # Theme
├── data/
│   └── YourCabs.csv     # Dataset (used by the EDA page)
└── models/             # Created by train_model.py
    ├── best_model.pkl
    ├── artifacts.pkl   # imputers, zone map, feature columns
    └── metrics.json    # scores + importances for the dashboards
```

---

## 🚀 Run it locally

```bash
pip install -r requirements.txt
python train_model.py      # (optional — pre-built artifacts are included)
streamlit run app.py
```

Then open the URL Streamlit prints (default http://localhost:8501).

---

## ☁️ Deploy on Streamlit Community Cloud (free)

1. Push this folder to a **public GitHub repo**.
2. Go to **share.streamlit.io → New app**.
3. Select the repo and set **Main file path** to `app.py`.
4. Deploy.

The `models/` artifacts are committed (~180 KB total), so the cloud app runs
immediately without retraining. If you change the pipeline, re-run
`train_model.py` locally and push the new artifacts.

---

## 🔧 Notes & honest fixes over the original notebook

- **Train/serve parity** — all feature logic lives in one shared module.
- **Correct target encoding** — the pickup-zone cancellation rate is mapped with
  `.map()` and fitted on training data only, fixing an index-alignment issue and
  preventing test-set leakage that was present in the original notebook.
- Distances use a vectorised Haversine formula (matches geopy to ~0.3% on these
  short urban hops) so the deployed app needs no GEOS/geopy system libraries.

---

*Dataset: YourCabs, Bangalore. Project by Gursimar Singh Kohli (CSE-AIML), Summer Training.*
