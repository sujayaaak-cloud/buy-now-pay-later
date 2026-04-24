# 💳 BNPL Loan Default Prediction & Risk Analysis Dashboard

A Streamlit dashboard that predicts Buy Now Pay Later (BNPL) loan default risk using Logistic Regression and K-Means clustering.

## 🚀 Live Demo
> Deploy on [Streamlit Community Cloud](https://streamlit.io/cloud)

## 📂 Project Structure

```
├── app.py                    # Main Streamlit dashboard
├── bnpl_sample_40000.csv     # Dataset (40,000 loan records)
├── model_lr.pkl              # Trained Logistic Regression model
├── scaler.pkl                # StandardScaler for feature normalization
├── model_kmeans.pkl          # K-Means clustering model (3 segments)
├── requirements.txt          # Python dependencies
└── README.md
```

## 📊 Dashboard Tabs

| Tab | Description |
|-----|-------------|
| 📊 EDA | Dataset preview, default distribution, feature histograms |
| 📈 Insights | Box plots by default status, risk drivers, threshold analysis |
| 🔮 Prediction | Real-time default probability + rule-based risk flags |

## ⚙️ How to Run Locally

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/bnpl-risk-dashboard.git
cd bnpl-risk-dashboard

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## 🤖 Models Used

- **Logistic Regression** — binary classifier (Default: 0/1), outputs probability
- **K-Means (k=3)** — segments customers into 3 risk clusters
- **StandardScaler** — normalizes all 16 input features

## 📈 Risk Logic

### Model-Based
| Probability | Risk Level |
|-------------|------------|
| < 35%       | 🟢 LOW     |
| 35% – 50%   | 🟡 MEDIUM  |
| > 50%       | 🔴 HIGH    |

### Rule-Based (Data-Driven Thresholds)
If **3 or more** of the following conditions are true → **HIGH RISK**:
- CreditScore ≤ 627
- DTI Ratio ≥ 0.42
- Income ≤ ₹48,955
- Interest Rate ≥ 14.48%

## 🌍 Business Problem
BNPL platforms face high default rates due to limited credit checks. This dashboard enables lenders to:
- Identify risky customers **before** approval
- Make data-driven lending decisions
- Promote **responsible lending**

## 📋 Dataset
- 40,000 synthetic loan records
- Source: Kaggle (consumer credit dataset)
- Target: `Default` (0 = No Default, 1 = Default)
- Base default rate: ~11.7%
