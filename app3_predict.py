import streamlit as st
from model_data import predict_probabilities


def show_predict_page():
    def set_bg_hack_url():
        st.markdown(
         f"""
         <style>
         .stApp {{
             background: url("https://www.oie.int/app/uploads/2021/04/microsoftteams-image-1.jpeg");
             background-size: cover
         }}
         </style>
         """,
         unsafe_allow_html=True
     )



    set_bg_hack_url()


    st.title("Covid-19 Death Prediction Application")
    st.write("Created By: Derek Westjohn and Elizabeth Severance")
    st.write("""### Features For Predicting Death Probability """)

    years = (2020, 2021)
    months = tuple(range(1, 13))

    regions = (
    "Southern",
    "North West",
    "South West",
    "Pacific Coastal",
    "Rocky Mountains",
    "New England",
    "Mid Atlantic",
    "Oceanic",
    "Mid West",
    "Caribbean"
    )

    sexes = (
    "Male",
    "Female"
    )


    years = st.selectbox("Year", years)
    months = st.selectbox("Month", months)
    regions = st.selectbox("Region", regions)
    sexes = st.selectbox("Sex", sexes)

    age = st.slider("Age", 0, 90, 30, step=10)

    ok = st.button("Calculate Death Probability")

    if ok:
        probabilities = predict_probabilities(years, months, regions, sexes, age)
        st.subheader(f"Based on the selected features above: ")
        st.subheader(f"The probability of living from Covid-19: {probabilities[0]:.0%}")
        st.subheader(f"The probability of dying from Covid-19: {probabilities[1]:.0%}")
