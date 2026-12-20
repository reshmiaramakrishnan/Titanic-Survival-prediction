import streamlit as st
import pandas as pd
import joblib

FEATURES = ["pclass", "sex", "age", "fare"]

st.set_page_config(page_title="Titanic Survival Predictor")

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("Titanic Survival Prediction 🚢")
st.write("Predict passenger survival using a Machine Learning model.")

try:
    model = load_model()

    pclass = st.selectbox("Ticket Class", [1, 2, 3])

    sex = st.radio("Gender", ["Female", "Male"])

    age = st.slider("Age", 1, 80, 30)

    fare = st.slider("Fare", 0, 500, 30)

    if st.button("Predict Survival"):
        sex_value = 1 if sex == "Female" else 0

        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        if prediction == 1:
            st.success("Prediction: Passenger may survive!")
        else:
            st.error("Prediction: Passenger may not survive.")

        st.metric("Survival Probability", f"{probability:.1%}")

except FileNotFoundError:
    st.error("Model file not found. Please add model.joblib.")

except Exception as e:
    st.error(f"Something went wrong: {e}")

st.caption("Educational ML project using the Titanic dataset. Not real-world advice.")