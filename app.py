import streamlit as st

st.set_page_config(page_title="Classification Studio", page_icon="📊",
                   layout="wide", initial_sidebar_state="expanded")

pages = [
    st.Page("pages/home.py",           title="Home", default=True),
    st.Page("pages/import_data.py",    title="1. Import data"),
    st.Page("pages/visualize.py",      title="2. Visualize"),
    st.Page("pages/preprocessing.py",  title="3. Preprocessing"),
    st.Page("pages/classification.py", title="4. Classification"),
    st.Page("pages/evaluation.py",     title="5. Evaluation"),
    st.Page("pages/prediction.py",     title="6. Prediction")
]

pg = st.navigation(pages, position="hidden")

st.sidebar.title("Classification Studio")
for p in pages:
    st.sidebar.page_link(p)

pg.run()
