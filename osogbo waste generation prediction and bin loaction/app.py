import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ================================
# File paths
# ================================
file_path = "mlr and rfr waste generation prediction.xlsx"
model_file = "waste_model.pkl"

# Wards (sheet names)
wards = ["otun Balogun A", " Baba kekere", "Ata Oja A", "Ekerin", "Alagbaa", "Jagun B"]

# ================================
# Load and preprocess data
# ================================
all_data = []
for ward in wards:
    df = pd.read_excel(file_path, sheet_name=ward)
    df['Ward'] = ward
    all_data.append(df)

combined_df = pd.concat(all_data, ignore_index=True)

# One-hot encode occupation
combined_df = pd.get_dummies(combined_df, columns=['Primary Occupation Category'], prefix='Occ')

# Define features and target
model_A_features = ['Household Size (people)', 'Income_Naira', 'waste sorting', 'waste Burning'] + \
                   [col for col in combined_df.columns if col.startswith('Occ_')]
target = 'Weekly_Waste_L_proxy'

# Handle missing values
X_A = combined_df[model_A_features].fillna(combined_df[model_A_features].mean())
y_A = combined_df[target].fillna(combined_df[target].mean())

# ================================
# Train/load model
# ================================
if os.path.exists(model_file):
    model = joblib.load(model_file)
else:
    X_train, X_test, y_train, y_test = train_test_split(X_A, y_A, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=200, random_state=42).fit(X_train, y_train)
    joblib.dump(model, model_file)

# Split for evaluation
X_train, X_test, y_train, y_test = train_test_split(X_A, y_A, test_size=0.2, random_state=42)
y_pred = model.predict(X_test)

# Evaluation metrics
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# ================================
# Streamlit UI
# ================================
st.set_page_config(page_title="Waste Prediction App", layout="wide")

# Custom CSS (soft background)
st.markdown("""
    <style>
        .stApp {
            background-color: #F5F5F5;
            color: #1E1E1E;
        }
        h1, h2, h3, h4, h5, h6 {
            color: #2C3E50;
        }
        .stButton>button {
            background-color: #2E86C1;
            color: white;
            border-radius: 8px;
            padding: 0.5em 1em;
            font-weight: bold;
        }
        .stButton>button:hover {
            background-color: #1B4F72;
            color: #F5F5F5;
        }
        .stRadio>div>label, .stSelectbox label, .stNumberInput label {
            font-weight: 600;
            color: #2C3E50;
        }
    </style>
""", unsafe_allow_html=True)


st.title("♻️ Osogbo Household Waste Generation Prediction by Oyelola Ibrahim")
st.markdown("### Predict weekly household waste generation and view insights")

# ================================
# Layout: Two Columns
# ================================
left, right = st.columns([1,2])

# ---- LEFT: Inputs + Prediction ----
with left:
    st.header("🏠 Household Inputs")

    household_size = st.number_input("👪 Household Size (people)", min_value=1, value=4, step=1)
    income = st.number_input("💰 Monthly Income (₦)", min_value=0, value=50000, step=1000)
    waste_sorting = st.radio("🗂️ Waste Sorting?", ["No", "Yes"])
    waste_burning = st.radio("🔥 Waste Burning?", ["No", "Yes"])

    # Convert Yes/No to binary
    waste_sorting = 1 if waste_sorting == "Yes" else 0
    waste_burning = 1 if waste_burning == "Yes" else 0

    # Occupation
    occupation_options = [col for col in X_A.columns if col.startswith("Occ_")]
    selected_occupation = st.selectbox("👨‍🔧 Occupation", occupation_options)

    # Prepare input
    input_data = pd.DataFrame(np.zeros((1, len(X_A.columns))), columns=X_A.columns)
    input_data['Household Size (people)'] = household_size
    input_data['Income_Naira'] = income
    input_data['waste sorting'] = waste_sorting
    input_data['waste Burning'] = waste_burning
    if selected_occupation in input_data.columns:
        input_data[selected_occupation] = 1

    if st.button("🚀 Predict"):
        prediction = model.predict(input_data)[0]
        st.success(f"Predicted Weekly Waste: **{prediction:.2f} Litres**")

# ---- RIGHT: Visuals ----
with right:
    st.header("📊 Insights & Model Performance")

    col1, col2, col3 = st.columns(3)
    col1.metric("RMSE", f"{rmse:.2f}")
    col2.metric("MAE", f"{mae:.2f}")
    col3.metric("R²", f"{r2:.2f}")

    # Scatter plot
    st.subheader("🔍 Actual vs Predicted")
    fig, ax = plt.subplots()
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.7, ax=ax)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', label="Perfect Fit")
    ax.set_xlabel("Actual Waste (L)")
    ax.set_ylabel("Predicted Waste (L)")
    ax.legend()
    st.pyplot(fig)

    # Feature Importance
    st.subheader("🌟 Feature Importance")
    importances = pd.DataFrame({
        "Feature": X_A.columns,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    fig, ax = plt.subplots(figsize=(6,5))
    sns.barplot(x="Importance", y="Feature", data=importances.head(10), ax=ax)
    st.pyplot(fig)

    # Waste Distribution
    st.subheader("📦 Waste Distribution")
    combined_df['Predicted_Waste'] = model.predict(X_A)
    fig, ax = plt.subplots(figsize=(6,4))
    sns.histplot(combined_df['Predicted_Waste'], bins=20, kde=True, ax=ax, color="skyblue")
    ax.set_xlabel("Predicted Waste (L)")
    ax.set_ylabel("Households")
    st.pyplot(fig)
