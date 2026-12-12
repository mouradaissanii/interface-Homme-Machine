import streamlit as st

from utils import load_data

st.header("Import Data", text_alignment="center")

file = st.file_uploader("Upload a file", type=[
                        "csv", "xlsx", "xls", "arff"])
if file is not None:
    # Load only if it's a new file
    if st.session_state.get("file_name") != file.name:
        st.session_state["df"] = load_data(file)
        st.session_state["file_name"] = file.name

    # Load dataset + First 5 lines + Shape
    df = st.session_state["df"]
    st.success(f"File loaded: {file.name}")
    st.subheader("First 5 lines :")
    st.dataframe(df.head())
    st.write("Shape:", df.shape)

elif "df" in st.session_state:
    # Dataset is already in memory
    df = st.session_state["df"]
    st.info(
        f"Dataset already loaded: {st.session_state.get('file_name', '')}")
else:
    st.info("Upload a file to start.")
