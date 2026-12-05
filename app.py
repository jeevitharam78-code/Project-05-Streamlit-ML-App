
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# --------------------------------
# 2. FEATURE ORDER
# --------------------------------

FEATURES = ["pclass", "sex", "age", "fare"]

# --------------------------------
# 3. LOAD TRAINED MODEL
# --------------------------------

@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "model.joblib"
    return joblib.load(model_path)

# --------------------------------
# 4. APPLICATION TITLE
# --------------------------------

st.title("🚢 Titanic Survival Prediction App")

st.write(
    "Enter passenger details below to estimate "
    "the probability of survival using a Machine Learning model."
)

st.divider()

# --------------------------------
# 5. USER INPUTS
# --------------------------------

st.subheader("Enter Passenger Details")

pclass = st.selectbox(
    "Passenger Ticket Class",
    [1, 2, 3]
)

sex = st.radio(
    "Passenger Sex",
    ["Female", "Male"],
    horizontal=True
)

age = st.slider(
    "Passenger Age",
    min_value=1,
    max_value=80,
    value=30
)

fare = st.slider(
    "Ticket Fare",
    min_value=0.0,
    max_value=500.0,
    value=30.0,
    step=1.0
)

st.divider()

# --------------------------------
# 6. PREDICTION BUTTON
# --------------------------------

if st.button("Predict Survival", type="primary"):

    try:
        model = load_model()

        # Convert sex into numerical value
        sex_value = 1 if sex == "Female" else 0

        # Create input DataFrame
        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        # Generate prediction
        prediction = model.predict(input_data)[0]

        # Get survival probability
        probabilities = model.predict_proba(input_data)[0]

        survival_probability = probabilities[
            list(model.classes_).index(1)
        ]

        # Display result
        st.subheader("Prediction Result")

        st.metric(
            "Estimated Survival Probability",
            f"{survival_probability:.2%}"
        )

        st.progress(float(survival_probability))

        if prediction == 1:
            st.success(
                "The model predicts that the passenger may have survived."
            )
        else:
            st.warning(
                "The model predicts that the passenger may not have survived."
            )

        st.caption(
            "This is an educational prediction based on a historical "
            "Titanic dataset. It is not a guarantee or real-world advice."
        )

    except FileNotFoundError:
        st.error(
            "The model file is missing. Please add model.joblib "
            "to the project folder."
        )

    except Exception as e:
        st.error(
            "Something went wrong while generating the prediction."
        )
        st.info("Please check your model and input configuration.")

# --------------------------------
# 7. FOOTER
# --------------------------------

st.divider()

st.caption(
    "Project 05 | Data Science and AI | InternCircle"
)
