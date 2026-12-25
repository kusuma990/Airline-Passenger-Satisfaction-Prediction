
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Airline Passenger Satisfaction Prediction",
    page_icon="✈️",
    layout="wide"
)

# --------------------------------------------------
# 2. LOAD TRAINED MACHINE LEARNING MODEL
# --------------------------------------------------

MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "airline_satisfaction_pipeline.joblib"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
    st.success("Model loded successfully!")
except Exception as e:
    st.error(f"Unable to load the trained model: {e}")
    st.stop()

# --------------------------------------------------
# 3. APPLICATION TITLE
# --------------------------------------------------

st.title("✈️ Airline Passenger Satisfaction Prediction")

st.write(
    "Enter passenger travel details and service ratings "
    "to predict passenger satisfaction using Machine Learning."
)

st.divider()

# --------------------------------------------------
# 4. PASSENGER INFORMATION
# --------------------------------------------------

st.subheader("1. Passenger Information")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

with col2:
    age = st.number_input(
        "Age",
        min_value=1,
        max_value=100,
        value=30
    )

with col3:
    customer_type = st.selectbox(
        "Customer Type",
        ["First-time", "Returning"]
    )

# --------------------------------------------------
# 5. TRAVEL INFORMATION
# --------------------------------------------------

st.subheader("2. Travel Information")

col1, col2, col3 = st.columns(3)

with col1:
    travel_type = st.selectbox(
        "Type of Travel",
        ["Business", "Personal"]
    )

with col2:
    travel_class = st.selectbox(
        "Class",
        ["Business", "Economy", "Economy Plus"]
    )

with col3:
    flight_distance = st.number_input(
        "Flight Distance",
        min_value=0,
        value=1000
    )

# --------------------------------------------------
# 6. FLIGHT DELAY INFORMATION
# --------------------------------------------------

st.subheader("3. Flight Delay Information")

col1, col2 = st.columns(2)

with col1:
    departure_delay = st.number_input(
        "Departure Delay (minutes)",
        min_value=0,
        value=0
    )

with col2:
    arrival_delay = st.number_input(
        "Arrival Delay (minutes)",
        min_value=0.0,
        value=0.0
    )

# --------------------------------------------------
# 7. SERVICE RATINGS
# --------------------------------------------------

st.subheader("4. Passenger Service Ratings")

st.caption("Provide ratings between 0 and 5.")

def rating_input(label):
    return st.slider(
        label,
        min_value=0,
        max_value=5,
        value=3,
        step=1
    )

rating_cols = [
    "Departure and Arrival Time Convenience",
    "Ease of Online Booking",
    "Check-in Service",
    "Online Boarding",
    "Gate Location",
    "On-board Service",
    "Seat Comfort",
    "Leg Room Service",
    "Cleanliness",
    "Food and Drink",
    "In-flight Service",
    "In-flight Wifi Service",
    "In-flight Entertainment",
    "Baggage Handling"
]

ratings = {}

col1, col2 = st.columns(2)

for i, feature in enumerate(rating_cols):
    with col1 if i % 2 == 0 else col2:
        ratings[feature] = rating_input(feature)

# --------------------------------------------------
# 8. CREATE INPUT DATAFRAME
# --------------------------------------------------

input_data = {
    "Gender": gender,
    "Age": age,
    "Customer Type": customer_type,
    "Type of Travel": travel_type,
    "Class": travel_class,
    "Flight Distance": flight_distance,
    "Departure Delay": departure_delay,
    "Arrival Delay": arrival_delay
}

input_data.update(ratings)

input_df = pd.DataFrame([input_data])

# --------------------------------------------------
# 9. MAKE PREDICTION
# --------------------------------------------------

st.divider()

if st.button("Predict Passenger Satisfaction", type="primary"):

    try:
        prediction = model.predict(input_df)[0]

        st.subheader("Prediction Result")

        if prediction == "Satisfied":
            st.success("The passenger is predicted to be SATISFIED.")
            st.balloons()
        else:
            st.warning(
                "The passenger is predicted to be "
                "NEUTRAL OR DISSATISFIED."
            )

        # Display prediction probabilities
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]

            probability_df = pd.DataFrame({
                "Satisfaction Class":
                    model.named_steps["model"].classes_,
                "Probability (%)": probabilities * 100
            })

            st.subheader("Prediction Probabilities")

            st.dataframe(
                probability_df,
                use_container_width=True,
                hide_index=True
            )

            st.bar_chart(
                probability_df.set_index("Satisfaction Class")
            )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Airline Passenger Satisfaction Prediction | "
    "Machine Learning Project | Educational Use"
)
