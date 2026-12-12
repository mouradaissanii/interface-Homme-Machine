import streamlit as st

st.set_page_config(page_title="Classification Studio", page_icon="📊",
                   layout="wide", initial_sidebar_state="expanded")

pages = [
    st.Page("pages/home.py",    title="1. Accueil"),
    st.Page("pages/import_data.py",    title="2. Import data"),
    st.Page("pages/visualize.py",      title="3. Visualize"),
    st.Page("pages/preprocessing.py",  title="4. Preprocessing"),
    st.Page("pages/classification.py", title="5. Classification"),
    st.Page("pages/evaluation.py",     title="6. Evaluation"),
    st.Page("pages/prediction.py",     title="7. Prediction"),
]

pg = st.navigation(pages, position="hidden")

st.sidebar.title("Classification Studio")
for p in pages:
    st.sidebar.page_link(p)

pg.run()
