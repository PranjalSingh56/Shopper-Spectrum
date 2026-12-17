# 🛒 Shopper Spectrum: Customer Segmentation & Product Recommendations in E-Commerce

An end-to-end retail analytics project built on online-retail transaction data. It segments customers using **RFM analysis with KMeans clustering**, recommends products using **item-based collaborative filtering**, and presents everything in an interactive **Streamlit dashboard**.

**Live app:** (https://ffsas2cksm6cronivbe5vv.streamlit.app/)

---

## Table of Contents
- [Project Overview](#project-overview)
- [Business Use Cases](#business-use-cases)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Streamlit App](#streamlit-app)
- [Repository Structure](#repository-structure)
- [Installation & Usage](#installation--usage)
- [Deployment](#deployment)
- [Tech Stack](#tech-stack)
- [Future Improvements](#future-improvements)

---

## Project Overview

E-commerce businesses generate large volumes of transaction data. This project turns that data into two practical tools:

1. **Customer segmentation:** groups customers by Recency, Frequency and Monetary value (RFM) so marketing teams can target each group differently.
2. **Product recommendation:** suggests products that customers tend to buy together, using cosine similarity on purchase history.

**Problem types:** Unsupervised Machine Learning (Clustering) · Collaborative Filtering (Recommendation System)

## Business Use Cases

- Targeted marketing campaigns by customer segment
- Personalized product recommendations on e-commerce platforms
- Identifying at-risk customers for retention programs
- Pricing strategies informed by purchase behavior
- Inventory planning based on customer demand patterns

## Dataset

Online retail transactions with the following columns:

| Column | Description |
|---|---|
| `InvoiceNo` | Transaction number (starts with `C` for cancellations) |
| `StockCode` | Unique product code |
| `Description` | Product name |
| `Quantity` | Number of units purchased |
| `InvoiceDate` | Date and time of the transaction |
| `UnitPrice` | Price per unit |
| `CustomerID` | Unique customer identifier |
| `Country` | Customer's country |

> The dataset (`online_retail.csv`) is not stored in this repository because of its size. Place it, or a `.zip` containing it, next to `app.py` to enable the Overview, Customer segments and Data tabs. You can also upload it from the app's sidebar when it is missing.

## Methodology

The full workflow is in `untitled21.py`, which was exported from a notebook.

### 1. Data preprocessing
- Removed rows with missing `CustomerID`
- Excluded cancelled invoices (`InvoiceNo` starting with `C`)
- Removed rows with zero or negative `Quantity` or `UnitPrice`
- Created a `TotalSpend` column (`Quantity × UnitPrice`)

### 2. Exploratory data analysis
- Transaction volume by country
- Top-selling products
- Purchase trends over time
- Monetary distribution per transaction and per customer
- RFM distributions

### 3. Customer segmentation (RFM + KMeans)

**Features**

| Feature | Definition |
|---|---|
| **Recency** | Days between the latest date in the dataset (plus one day) and the customer's last purchase |
| **Frequency** | Number of unique invoices per customer |
| **Monetary** | Total amount spent by the customer |

**Modelling**
- Standardised RFM values with `StandardScaler`
- Evaluated k = 2 to 8 using the **elbow method** (inertia) and **silhouette score**
- Selected **k = 4** and trained the final `KMeans` model
- Labelled each cluster by ranking its average Monetary value:

| Segment | Profile | Suggested action |
|---|---|---|
| **High-value** | Recent, frequent, large orders | Early access and loyalty rewards |
| **Regular** | Steady, dependable repeat purchases | Cross-sell related products |
| **Occasional** | Infrequent buyers with modest spend | Timely reminders and seasonal offers |
| **At-risk** | Long inactive, low historical spend | Win-back campaign before they churn |

### 4. Product recommendation (item-based collaborative filtering)
- Kept the **1,500 most frequently purchased products**
- Built a product × customer purchase matrix and converted it to binary (bought or not)
- Computed **cosine similarity** between products
- For a chosen product, returns the most similar products

### 5. Saved artifacts

| File | Purpose |
|---|---|
| `scaler.pkl` | Fitted `StandardScaler` for RFM inputs |
| `kmeans_model.pkl` | Trained KMeans model (k = 4) |
| `item_similarity_df.pkl` | 1,500 × 1,500 product similarity matrix |

## Streamlit App

The dashboard has four tabs, plus sidebar filters for order dates and countries (applied to the Overview tab).

| Tab | What it does |
|---|---|
| **Overview** | KPIs (revenue, customers, orders, average order value), monthly revenue, revenue by country, best-selling products, and an order value distribution with an adjustable cap |
| **Customer segments** | Classify a single customer by entering days since last order, number of orders and total spend. Also shows segment sizes, a 3D segment map of RFM, and an on-demand elbow and silhouette analysis |
| **Recommendations** | Pick a product and see the most similar products (3 to 10 results) as a chart and a table with similarity scores |
| **Data** | Search product descriptions in the cleaned transactions and download the matching rows as CSV |

## Repository Structure

```
Shopper-Spectrum/
├── app.py                    # Streamlit dashboard
├── untitled21.py             # Data cleaning, EDA, RFM, clustering and recommender code
├── scaler.pkl                # Fitted StandardScaler
├── kmeans_model.pkl          # Trained KMeans model
├── item_similarity_df.pkl    # Product similarity matrix
├── requirements.txt          # Python dependencies
└── README.md
```

## Installation & Usage

**Prerequisites:** Python 3.11 or 3.12

```bash
# 1. Clone the repository
git clone https://github.com/PranjalSingh56/Shopper-Spectrum.git
cd Shopper-Spectrum

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the dataset next to app.py (online_retail.csv or a .zip containing it)

# 5. Run the app
python -m streamlit run app.py
```

The app opens at `http://localhost:8501`.

> **Note:** The `.pkl` files were created with scikit-learn 1.6.1. Keep that version, as pinned in `requirements.txt`, so the models load without errors.

## Deployment

The app is deployed on **Streamlit Community Cloud**:

1. Push the repository to GitHub, with `requirements.txt` in the root.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Select the repository, branch `main` and main file `app.py`.
4. Under **Advanced settings**, choose Python 3.11 or 3.12, then click **Deploy**.

## Tech Stack

**Language:** Python
**Data & ML:** Pandas, NumPy, scikit-learn (StandardScaler, KMeans, cosine similarity)
**Visualization:** Plotly, Matplotlib, Seaborn
**App:** Streamlit

## Future Improvements

- Apply a log transform to RFM values before scaling to reduce skew
- Add a customer-level recommendation option ("customers like you also bought")
- Compare KMeans with hierarchical clustering and DBSCAN
- Add a text box for typing a product name directly, with partial matching

## Author

**Pranjal Singh**
GitHub: [@PranjalSingh56](https://github.com/PranjalSingh56)
