import streamlit as st
import joblib

vectorizer = joblib.load("vectorizer.jb")
model = joblib.load("LogisticRegressionModel.jb")

st.title("Fake News Detector(ML Project SU2025)")
st.write("Enter a news article below:")

article_input = st.text_area("News Article:","")

if st.button("Check News"):
    if article_input.strip():
        transform_input = vectorizer.transform([article_input])
        prediction = model.predict(transform_input)

        if prediction[0]==1:
            st.success("This News is Real!  :)")
        else:
            st.error("This News is Fake!  :( ")
    else:
        st.warning("Please Enter any text to continue")