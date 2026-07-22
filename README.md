Set-Content -Path "README.md" -Value @"
# ⚙️ Lightweight Production AutoML Framework

A modern, high-performance, and lightweight Automated Machine Learning (AutoML) framework featuring dual interface support: a **Custom React/Vite Frontend** and a **Streamlit Dashboard**, powered by a robust **FastAPI backend** and **Optuna** hyperparameter optimization.

---

## ✨ Key Features

* **Zero-Click Target Auto-Detection:** Automatically inspects uploaded tabular CSV datasets, identifies features, infers task types (Classification or Regression), and selects target columns.
* **Advanced Hyperparameter Optimization:** Leverages Optuna to tune baseline algorithms, Random Forests, and XGBoost models efficiently.
* **Dual Interface Architecture:** 
  * 🖥️ **React Frontend (`http://localhost:5173`):** Modern glassmorphism UI built with Vite, Lucide icons, and real-time processing states.
  * ⚡ **Streamlit Dashboard (`http://localhost:8501`):** Native Python-based web app layout for fast prototyping and instant data previews.
* **Unified Pipeline Export:** Compiles preprocessing pipelines and winning model estimators into a single, highly portable `.pkl` artifact (`best_model.pkl`) for production inference.

---

## 🛠️ Project Structure

```text
automl_framework/
│
├── backend/
│   ├── models/                # Saved model artifacts (.pkl)
│   ├── api.py                 # FastAPI backend server
│   ├── app.py                 # Streamlit dashboard interface
│   ├── pipeline.py            # AutoML training & preprocessing logic
│   └── requirements.txt       # Python dependencies
│
└── frontend/                  # React + Vite application
    ├── src/
    │   ├── App.jsx            # Main dashboard component
    │   └── App.css            # Custom glassmorphic styling
    ├── package.json
    └── vite.config.js
