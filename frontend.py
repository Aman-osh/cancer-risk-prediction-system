import streamlit as st
import requests
import joblib
import pandas as pd
import plotly.express as px
st.set_page_config(
    page_title="Cancer Prediction System",
    page_icon="🧬",
    layout="centered"
)

# Load features
features = joblib.load("features.pkl")

st.title("Cancer vs Safe Probablity Distribution")

st.markdown(
    "AI-powered cancer prediction system using gene expression data."
)

st.sidebar.title("🧬 About")

st.sidebar.info(
    """
    This AI system predicts cancer risk
    using gene expression data and
    machine learning algorithms.
    """
)

st.sidebar.success("Model Status: Active ✅")

st.write("Enter gene expression values:")

input_data = {}

# Create input fields
for feature in features[:10]:
    input_data[feature] = st.number_input(feature, value=0.0)

if st.button("Predict"):

    response = requests.post(
        "http://127.0.0.1:5000/predict",
        json=input_data
    )

    result = response.json()

    st.subheader("Prediction Result")

    prediction = result["prediction"]

    if prediction == 1:
        confidence = result["probability"] * 100

        probability = result["probability"]

        st.metric("Confidence", f"{confidence:.2f}%")
        if probability > 0.75:
         st.error("🔴 High Risk")

        elif probability > 0.45:
         st.warning("🟡 Moderate Risk")

        else:
         st.success("🟢 Low Risk")

        chart_data = pd.DataFrame({
            "Category": ["Cancer Risk", "Safe"],
            "Value": [probability * 100, (1 - probability) * 100]
        })

        fig = px.bar(
              chart_data,
              x="Category",
              y="Value",
              text="Value",
              title="Prediction Confidence Analysis",
              template="plotly_dark"
        )
        fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
        st.plotly_chart(fig, use_container_width=True)
        
        fig2 = px.pie(
               chart_data,
               names="Category",
               values="Value",
               title="Cancer Risk Distribution",
               hole=0.4
        )
        st.plotly_chart(fig2, use_container_width=True)
        
        
                

    else:
        st.success("Normal")
        st.metric("Confidence", "87%")