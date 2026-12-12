import streamlit as st

st.title("📊 Classification Studio", text_alignment="center")
st.subheader("Welcome to your Data Mining workspace", text_alignment="center")
st.markdown(
    "<p style='text-align:center'>Load a dataset, clean it, train classification "
    "models and compare them, all without writing any code.</p>",
    unsafe_allow_html=True,
)
st.divider()

st.subheader("How it works")
c1, c2, c3 = st.columns(3)
c1.markdown("**1. Import**  \nUpload a CSV, Excel or ARFF file.")
c2.markdown("**2. Explore**  \nTypes, histograms, correlations and box plots.")
c3.markdown(
    "**3. Preprocess**  \nMissing values, outliers, split, scaling and encoding.")

c4, c5, c6 = st.columns(3)
c4.markdown(
    "**4. Classify**  \nKNN, Naive Bayes and decision trees (C4.5, CART).")
c5.markdown(
    "**5. Evaluate**  \nAccuracy, precision, recall, F1-score and confusion matrix.")
c6.markdown("**6. Predict**  \nEnter a new instance and get the predicted class.")

st.divider()
st.page_link("pages/import_data.py",
             label="Get started: import your data", icon="➡️")
