import streamlit as st
import joblib
import pandas as pd
import plotly.express as px

# Page config
st.set_page_config(
    page_title="Cancer Prediction System",
    page_icon="🧬",
    layout="centered"
)

# Load model and features
model = joblib.load("model.pkl")
features = joblib.load("features.pkl")

# Title
st.title("Cancer vs Safe Probability Distribution")

st.markdown(
    "AI-powered cancer prediction system using gene expression data."
)

# Sidebar
st.sidebar.title("🧬 About")

st.sidebar.info(
    """
    This AI system predicts cancer risk
    using gene expression data and
    machine learning algorithms.
    """
)

st.sidebar.success("Model Status: Active ✅")

# Input section
st.write("Enter gene expression values:")

input_data = {}

for feature in features:
    value = st.number_input(feature, value=0.0)
    input_data[feature] = value

# Predict button
if st.button("Predict"):

    # Convert input to DataFrame
    input_df = pd.DataFrame([input_data])

    # Prediction
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    result = {
        "prediction": int(prediction),
        "probability": float(probability)
    }

    st.subheader("Prediction Result")

    prediction = result["prediction"]
    probability = result["probability"]

    confidence = probability * 100

    st.metric("Confidence", f"{confidence:.2f}%")

    # Risk display
    if prediction == 1:

        if probability > 0.75:
            st.error("🔴 High Risk")

        elif probability > 0.45:
            st.warning("🟠 Moderate Risk")

        else:
            st.success("🟢 Low Risk")

    else:
        st.success("🟢 Normal")

    # Chart Data
    chart_data = pd.DataFrame({
        "Category": ["Cancer Risk", "Safe"],
        "Value": [probability * 100, (1 - probability) * 100]
    })

    # Bar chart
    fig = px.bar(
        chart_data,
        x="Category",
        y="Value",
        text="Value",
        title="Prediction Confidence Analysis",
        template="plotly_dark"
    )

    fig.update_traces(
        texttemplate='%{text:.2f}%',
        textposition='outside'
    )

    st.plotly_chart(fig, use_container_width=True)

    # Pie chart
    fig2 = px.pie(
        chart_data,
        names="Category",
        values="Value",
        title="Cancer Risk Distribution",
        hole=0.4
    )

    st.plotly_chart(fig2, use_container_width=True)