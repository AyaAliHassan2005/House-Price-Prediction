
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# ==========================================
# 2. LOAD SAVED MODELS
# ==========================================

@st.cache_resource
def load_models():
    lr_model = joblib.load("models/linear_regression.pkl")
    rf_model = joblib.load("models/random_forest.pkl")
    features = joblib.load("models/features.pkl")

    return lr_model, rf_model, features


lr_model, rf_model, features = load_models()

# ==========================================
# 3. HEADER
# ==========================================

st.title("🏠 California House Price Prediction")

st.write(
    "An interactive Machine Learning dashboard "
    "to predict house prices and compare different models."
)

st.divider()

# ==========================================
# 4. SIDEBAR
# ==========================================

st.sidebar.title("🏡 Project Information")

st.sidebar.write("House Price Prediction Project")

st.sidebar.markdown("---")

st.sidebar.subheader("Machine Learning Models")

st.sidebar.write("• Linear Regression")
st.sidebar.write("• Random Forest Regressor")

st.sidebar.markdown("---")

st.sidebar.subheader("Dataset")

st.sidebar.write("California Housing Dataset")
st.sidebar.write("20,640 Rows")
st.sidebar.write("8 Input Features")

# ==========================================
# 5. HOUSE INFORMATION INPUT
# ==========================================

st.header("🏡 Enter House Information")

st.write(
    "Enter the property details below to estimate its price."
)

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:

        med_inc = st.number_input(
            "Median Income",
            min_value=0.0,
            value=5.0,
            step=0.1
        )

        house_age = st.number_input(
            "House Age",
            min_value=0.0,
            value=20.0,
            step=1.0
        )

        ave_rooms = st.number_input(
            "Average Rooms",
            min_value=0.0,
            value=5.0,
            step=0.1
        )

        ave_bedrms = st.number_input(
            "Average Bedrooms",
            min_value=0.0,
            value=1.0,
            step=0.1
        )

    with col2:

        population = st.number_input(
            "Population",
            min_value=0.0,
            value=1000.0,
            step=10.0
        )

        ave_occup = st.number_input(
            "Average Occupancy",
            min_value=0.0,
            value=3.0,
            step=0.1
        )

        latitude = st.number_input(
            "Latitude",
            min_value=32.0,
            max_value=42.0,
            value=34.0,
            step=0.1
        )

        longitude = st.number_input(
            "Longitude",
            min_value=-125.0,
            max_value=-114.0,
            value=-118.0,
            step=0.1
        )

    predict_button = st.form_submit_button(
        "🔍 Predict House Price",
        use_container_width=True
    )

# ==========================================
# 6. PREDICTION
# ==========================================

if predict_button:

    input_data = pd.DataFrame(
        [[
            med_inc,
            house_age,
            ave_rooms,
            ave_bedrms,
            population,
            ave_occup,
            latitude,
            longitude
        ]],
        columns=features
    )

    # Model Predictions

    lr_prediction = lr_model.predict(input_data)[0]

    rf_prediction = rf_model.predict(input_data)[0]

    # Convert predictions to USD

    lr_price = lr_prediction * 100000

    rf_price = rf_prediction * 100000

    difference = abs(lr_price - rf_price)

    # Display Results

    st.divider()

    st.header("📊 Prediction Results")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Linear Regression")

        st.metric(
            "Predicted House Price",
            f"${lr_price:,.2f}"
        )

    with col2:

        st.subheader("Random Forest")

        st.metric(
            "Predicted House Price",
            f"${rf_price:,.2f}"
        )

    st.divider()

    st.subheader("📈 Model Comparison")

    st.metric(
        "Difference Between Predictions",
        f"${difference:,.2f}"
    )

    st.success(
        "Random Forest achieved better performance "
        "during model evaluation (R² = 0.8046)."
    )

    st.caption(
        "Predictions are estimates based on the California "
        "Housing dataset, not actual property valuations."
    )

# ==========================================
# 7. MODEL PERFORMANCE COMPARISON
# ==========================================

st.divider()

st.header("📊 Model Performance Comparison")

performance_data = pd.DataFrame({

    "Model": [
        "Linear Regression",
        "Random Forest"
    ],

    "MAE": [
        0.5332,
        0.3277
    ],

    "RMSE": [
        0.7456,
        0.5060
    ],

    "R2 Score": [
        0.5758,
        0.8046
    ]

})

st.subheader("Evaluation Metrics")

st.dataframe(
    performance_data,
    hide_index=True,
    use_container_width=True
)

col1, col2 = st.columns(2)

with col1:

    st.subheader("MAE & RMSE")

    st.bar_chart(
        performance_data.set_index("Model")[
            ["MAE", "RMSE"]
        ]
    )

with col2:

    st.subheader("R² Score")

    st.bar_chart(
        performance_data.set_index("Model")[
            ["R2 Score"]
        ]
    )

st.info(
    "Random Forest achieved lower MAE and RMSE "
    "and a higher R² score, making it the "
    "better-performing model on the test set."
)

# ==========================================
# 8. FEATURE IMPORTANCE
# ==========================================

st.divider()

st.header("🎯 Feature Importance Analysis")

st.write(
    "This chart shows how much each feature contributes "
    "to the Random Forest model's predictions."
)

importance_data = pd.DataFrame({

    "Feature": features,

    "Importance": rf_model.feature_importances_

}).sort_values(
    by="Importance",
    ascending=False
)

st.bar_chart(
    importance_data.set_index("Feature")
)

st.subheader("Feature Importance Values")

st.dataframe(
    importance_data,
    hide_index=True,
    use_container_width=True
)

# ==========================================
# 9. DATASET OVERVIEW
# ==========================================

st.divider()

st.header("📁 Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Total Records",
        "20,640"
    )

with col2:

    st.metric(
        "Input Features",
        "8"
    )

with col3:

    st.metric(
        "Target Variable",
        "MedHouseVal"
    )

st.subheader("Dataset Features")

dataset_info = pd.DataFrame({

    "Feature": [
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude"
    ],

    "Description": [
        "Median Income",
        "Median House Age",
        "Average Number of Rooms",
        "Average Number of Bedrooms",
        "Block Group Population",
        "Average Household Occupancy",
        "Geographical Latitude",
        "Geographical Longitude"
    ]

})

st.dataframe(
    dataset_info,
    hide_index=True,
    use_container_width=True
)

# ==========================================
# 10. PROJECT SUMMARY
# ==========================================

st.divider()

st.header("📌 Project Summary")

st.write("""
This project uses Machine Learning algorithms
to estimate California house prices.

Two regression models were trained and evaluated:

- Linear Regression
- Random Forest Regressor

Random Forest achieved the best evaluation results
with an R² score of approximately 0.8046.

The dashboard allows users to enter house information,
generate predictions, and compare model performance.
""")

st.success(
    "House Price Prediction Dashboard is Ready!"
)

# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "House Price Prediction Project | Machine Learning"
)
