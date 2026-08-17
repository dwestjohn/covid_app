import streamlit as st
from model_data import get_model_bundle


def show_explore_page():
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


    st.title("Modeling Summary: ")

    st.write("""
        ### Logistical Regression
    """)


    acc_butt = st.button("Show Model Accuracy Score")

    if acc_butt:
        bundle = get_model_bundle()
        st.subheader("Model Breakdown: ")
        st.write("Ridge Regression: ")
        st.write("Code = LogisticRegression(penalty='l2', solver='lbfgs', max_iter=500)")
        st.subheader(f"The model accuracy is: {bundle['accuracy']:.2%}")
        st.text(bundle["classification_report"])
        st.markdown("""
            The power of this Logistic Regression model accuracy comes from implementing the Ridge Regression penalty.
            This type of regularization prevents overfitting from occurring on the training dataset to ensure
            the testing dataset will perform to the best of its ability. The large variances between the training and testing
            data is how overfitting occurs. Ridge regression works by attempting to increase the bias or penalty 
            between the datasets. This increases the generalization between the two datasets, which creates a better fit. The additional penalty term equation
            added by using Ridge Regression on the model is: alpha * slope squared. This adjusts the slope based on a generalized 
            approach.
        """)
        st.image("https://i.stack.imgur.com/s71QZ.png", caption="Example of Ridge Regression.", width=250)
