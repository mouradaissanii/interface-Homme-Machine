
import streamlit as st

st.set_page_config(
    page_title="Home - Data Mining",
    page_icon="📊",
    layout="wide"
)

# Page title
st.title("📊 Data Mining & Machine Learning")
st.subheader("Welcome to your Data Mining workspace")

st.markdown("""
Explore your datasets, prepare your data and build
machine learning classification models through a simple interface.
""")

st.divider()

# Dataset information
st.header("📁 Dataset Overview")

if "df" in st.session_state:
    df = st.session_state["df"]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Number of Rows", df.shape[0])

    with col2:
        st.metric("Number of Columns", df.shape[1])

    with col3:
        st.metric("Missing Values", int(df.isna().sum().sum()))

    st.success("A dataset is currently loaded.")

else:
    st.info("No dataset loaded yet. Start by importing your data.")

st.divider()

# Main features
st.header("🚀 What can you do?")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📂 Data Management")
    st.markdown("""
    - **Import Data:** Upload CSV, Excel or ARFF files.
    - **Visualize:** Explore your dataset using tables and charts.
    - **Preprocessing:** Clean and prepare your data.
    """)

with col2:
    st.subheader("🤖 Machine Learning")
    st.markdown("""
    - **Classification:** Apply different classification algorithms.
    - **Evaluation:** Analyze model performance.
    - **Prediction:** Predict classes for new observations.
    """)

st.divider()

# Workflow
st.header("🔄 Project Workflow")

st.info("""
1. Import your dataset.
2. Explore and understand your data.
3. Apply preprocessing techniques.
4. Train classification models.
5. Evaluate the results.
6. Make predictions on new data.
""")

st.divider()

st.caption("Data Mining Project | Machine Learning Classification")
