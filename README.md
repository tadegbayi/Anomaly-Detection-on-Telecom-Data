# Telecom Anomaly Detection System

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/tadegbayi/Anomaly-Detection-on-Telecom-Data/HEAD?filepath=Telecom_Anomaly_Detection_Notebook.ipynb)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive machine learning project for detecting anomalies in telecom call data using unsupervised learning algorithms. This capstone project was developed for Rome Business School of Nigeria.

**🚀 [Launch Interactive Notebook](https://mybinder.org/v2/gh/tadegbayi/Anomaly-Detection-on-Telecom-Data/HEAD?filepath=Telecom_Anomaly_Detection_Notebook.ipynb)** - Run the notebook with interactive widgets directly in your browser!

## 📋 Project Overview

This project implements and compares 7 different unsupervised anomaly detection algorithms to identify unusual patterns in telecommunication call records. The system is trained on 2024 historical data and deployed to detect anomalies in 2025 production data.

### Key Features

- **Multi-Algorithm Comparison**: Evaluates 7 different anomaly detection models
- **Production-Ready Pipeline**: Train on historical data, predict on new data
- **Comprehensive Analysis**: Feature importance, visualization, and detailed statistics
- **Automated Model Selection**: Identifies best-performing model based on F1 score
- **Scalable Processing**: Handles large datasets with efficient sampling strategies

## 🎯 Business Problem

Telecom operators need to detect unusual calling patterns that may indicate:
- Fraudulent activities
- Network issues
- Unusual customer behavior
- Billing anomalies
- Service quality problems

## 🔬 Models Implemented

The project evaluates 7 anomaly detection algorithms:

1. **Isolation Forest** ⭐ (Best Model - F1: 0.8172)
2. **Local Outlier Factor (LOF)**
3. **K-Means Distance-Based Detection**
4. **Gaussian Mixture Model (GMM)**
5. **PCA Reconstruction Error**
6. **Elliptic Envelope**
7. **One-Class SVM**

## 📊 Dataset

### Training Data (2024)
- **File**: `Telecom_Data_2024.csv`
- **Records**: 400,000 (sampled from larger dataset)
- **Purpose**: Model training and hyperparameter tuning

### Prediction Data (2025)
- **File**: `Telecom_Data_2025.csv`
- **Records**: 82,268
- **Date Range**: January 1, 2025 - November 15, 2025

### Features Used

The model uses 6 carefully selected features:

| Feature | Type | Description |
|---------|------|-------------|
| `duration` | Numeric | Call duration in seconds |
| `charge` | Numeric | Call charge amount |
| `hour` | Temporal | Hour of day (0-23) |
| `dayofweek` | Temporal | Day of week (0-6) |
| `month` | Temporal | Month (1-12) |
| `call_direction_enc` | Categorical | Call direction (encoded) |

## 🚀 Getting Started

### 🌐 Run Online (No Installation Required)

Click the **Launch Binder** badge at the top to run the notebook with full interactivity in your browser:

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/tadegbayi/Anomaly-Detection-on-Telecom-Data/HEAD?filepath=Telecom_Anomaly_Detection_Notebook.ipynb)

**Features available in Binder:**
- ✅ Full interactive monthly analysis dashboard
- ✅ All visualizations and widgets work seamlessly
- ✅ No local installation needed
- ⏱️ Initial load may take 1-2 minutes

### 💻 Run Locally

#### Prerequisites

```bash
Python 3.12.4 or higher
```

#### Required Libraries

```python
numpy
pandas
matplotlib
seaborn
scikit-learn
scipy
joblib
ipywidgets
```

#### Installation

1. Clone the repository:
```bash
git clone https://github.com/tadegbayi/Anomaly-Detection-on-Telecom-Data.git
cd "Anomaly-Detection-on-Telecom-Data"
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure data files are present:
   - `Telecom_Data_2024.csv`
   - `Telecom_Data_2025.csv`

#### Running the Project

Open and run the Jupyter notebook:
```bash
jupyter notebook Telecom_Anomaly_Detection_Notebook.ipynb
```

Or run all cells in sequence within VS Code or JupyterLab.

## ✨ Interactive Features

This notebook includes an **Interactive Monthly Analysis Dashboard** that allows you to:
- 🎯 Select any month from January to November 2025
- 📊 View comprehensive statistics and visualizations dynamically
- 🔍 Analyze anomaly patterns for specific time periods
- 📈 Compare trends across different months

**Note:** The interactive dashboard works in:
- ✅ Local Jupyter/VS Code environments
- ✅ Binder (cloud-based)
- ❌ GitHub static view (shows code and last saved output only)

## 📈 Results

### Model Performance (on 2024 test data)

| Model | Precision | Recall | F1-Score | Anomaly Rate |
|-------|-----------|--------|----------|--------------|
| **Isolation Forest** | **0.6908** | **1.0000** | **0.8172** | 3.50% |
| PCA Reconstruction | 0.5839 | 1.0000 | 0.7374 | 4.14% |
| Gaussian Mixture | 0.5632 | 1.0000 | 0.7208 | 4.29% |
| K-Means Distance | 0.5439 | 1.0000 | 0.7048 | 4.44% |
| Elliptic Envelope | 0.5306 | 1.0000 | 0.6937 | 4.55% |
| Local Outlier Factor | 0.5131 | 1.0000 | 0.6785 | 4.71% |
| One-Class SVM | 0.4889 | 1.0000 | 0.6576 | 4.94% |

### 2025 Production Results

- **Total Records Analyzed**: 82,268
- **Anomalies Detected**: 2,015 (2.45%)
- **Normal Records**: 80,253 (97.55%)
- **Model Used**: Isolation Forest

### Feature Importance

Top features by importance (correlation with anomaly scores):

1. **Duration** (0.586) - Most influential
2. **Call Direction** (0.490)
3. **Charge** (0.397)
4. **Month** (0.242)
5. **Day of Week** (0.072)
6. **Hour** (0.046)

### Anomaly Characteristics (2025 Data)

- **Average charge (anomalies)**: ₦93,873.85
- **Average charge (normal)**: ₦3,513.20
- **Average duration (anomalies)**: 7,746 seconds (2.15 hours)
- **Average duration (normal)**: 460 seconds (7.67 minutes)

**Key Insight**: Anomalies are characterized by significantly longer call durations and higher charges.

## 📁 Project Structure

```
Capstone Project/
│
├── Telecom_Anomaly_Detection_Notebook.ipynb  # Main analysis notebook
│
├── Data Files/
│   ├── Telecom_Data_2024.csv                 # Training data
│   ├── Telecom_Data_2025.csv                 # Prediction data
│
├── Output Files/
│   ├── Telecom_Data_2025_with_predictions.csv      # Full dataset with predictions
│   ├── Telecom_Data_2025_anomalies_only.csv        # Only anomalous records
│   ├── feature_importance.csv                       # Feature importance scores
│   ├── evaluation_metrics_upd.csv                   # Model evaluation metrics
│
├── Model Artifacts/
│   ├── best_model_IsolationForest.joblib     # Trained model
│   ├── scaler.joblib                         # Feature scaler
│   ├── model_metadata.json                   # Model configuration
│
└── README.md                                  # This file
```

## 🔍 Key Findings

1. **Isolation Forest** emerged as the best model with the highest F1-score (0.8172) and best precision-recall balance

2. **Duration and Call Direction** are the most important features for anomaly detection

3. Anomalous calls are characterized by:
   - **26.7x higher charges** on average
   - **16.8x longer durations** on average
   - Concentration in specific cities (90% in ABUJA)

4. The 2025 anomaly rate (2.45%) is lower than the 2024 test contamination rate (3.50%), suggesting improved call patterns or different seasonal behavior

## 💡 Methodology

### 1. Data Preprocessing
- Feature engineering (temporal features extraction)
- Encoding categorical variables
- StandardScaler normalization
- Stratified sampling for training efficiency

### 2. Hyperparameter Tuning
- Grid search for Isolation Forest, LOF, and PCA
- Contamination rate optimization
- Cross-validation on synthetic anomalies

### 3. Model Evaluation
- Synthetic anomaly injection (10% extremely long/expensive calls)
- Precision, Recall, and F1-score calculation
- Comparative analysis across all models

### 4. Production Deployment
- Best model selection and serialization
- Application to 2025 production data
- Comprehensive reporting and visualization

## 📊 Visualizations Included

- Distribution analysis (duration, charge, temporal patterns)
- Correlation heatmaps
- Model performance comparison charts
- Feature importance rankings
- Category-wise importance analysis
- Anomaly distribution pie charts and bar plots

## 🛠️ Future Improvements

1. **Deep Learning**: Implement Autoencoders for pattern learning
2. **Real-time Detection**: Deploy as streaming API
3. **Explainability**: Add SHAP/LIME for individual prediction explanations
4. **Alerting System**: Integrate with monitoring dashboards
5. **Multi-class Anomalies**: Categorize anomaly types (fraud, error, unusual pattern)
6. **Temporal Analysis**: Time-series based anomaly detection

## 👥 Author

**Rome Business School of Nigeria - Capstone Project**

## 📄 License

This project is part of an academic capstone project.

## 🙏 Acknowledgments

- Rome Business School of Nigeria for project guidance
- Scikit-learn community for excellent ML tools
- Dataset providers

## 📞 Contact

For questions or collaboration opportunities, please reach out through the GitHub repository.

---

**Last Updated**: January 2026

**Status**: ✅ Production Ready
