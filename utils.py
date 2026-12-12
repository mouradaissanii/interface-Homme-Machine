# Helpers shared by several pages.
import io

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from scipy.io import arff


def load_data(file):
    name = file.name.lower()

    if name.endswith(".csv"):
        return pd.read_csv(file)

    elif name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(file)  # first sheet by default

    elif name.endswith(".arff"):
        content = file.getvalue().decode("utf-8")
        data, meta = arff.loadarff(io.StringIO(content))
        df = pd.DataFrame(data)
        # ARFF text columns come back as bytes (b'value'), so decode them
        for col in df.select_dtypes([object]).columns:
            df[col] = df[col].str.decode("utf-8")
        return df


def get_num_cols(df):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def get_cat_cols(df):
    return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]


def require_data():
    # Guard : stop the page if no dataset is loaded
    if "df" not in st.session_state:
        st.warning("Please import a dataset first.")
        st.stop()
    return st.session_state["df"]


def plot_boxplot(series, name):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.boxplot(series.dropna(), vert=False)
    ax.set_xlabel(name)
    ax.set_title(f"Box plot of {name}")
    st.pyplot(fig)
