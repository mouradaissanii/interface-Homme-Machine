import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from utils import plot_boxplot, require_data

st.header("Visualize", text_alignment="center")

df = require_data()

# ----------------- Display attributes type ------------------------------
st.subheader("Attributes Type :")
st.write(df.dtypes)
st.divider()

# ------------------ Display  values ----------------------------------
st.subheader("5 values :")
num_cols = [c for c in df if pd.api.types.is_numeric_dtype(df[c])]
cinq_valeurs = df[num_cols].describe(
).T[["min", "25%", "50%", "75%", "max"]]
cinq_valeurs.columns = ["min", "Q1", "mediane", "Q3", "max"]
st.write(cinq_valeurs)
st.divider()

# ---------------------- Display Histograms --------------------------------
st.subheader("Histograms :")
df[num_cols].hist(figsize=(14, 8), bins=30)
plt.tight_layout()
st.pyplot(plt.gcf())
st.divider()

# -------------------- Display Correlation Matrix -------------------------
st.subheader("Correlation matrix :")
corr = df[num_cols].corr()

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f",
            cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
ax.set_title("Correlation matrix")
st.pyplot(fig)
st.divider()

# -------------------- Display attributes categorical --------------------------------
st.subheader("Categorical attributes :")
cat_cols = [
    c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]

if not cat_cols:
    st.info("No categorical columns left (they have all been encoded).")
else:
    st.write("Categorical columns:", ", ".join(cat_cols))
    col = st.selectbox("Choose a categorical column",
                       cat_cols, key="cat_col")

    counts = df[col].value_counts(dropna=False)

    c1, c2 = st.columns(2)
    with c1:
        st.write(f"Distribution of **{col}**")
        st.dataframe(counts.rename("count"))
    with c2:
        fig, ax = plt.subplots(figsize=(5, 3))
        counts.plot(kind="bar", ax=ax, edgecolor="black")
        ax.set_ylabel("Count")
        st.pyplot(fig)
        plt.close(fig)
st.divider()

# ---------------------- Display Box plots ----------------------------------
st.subheader("Box plot :")
col = st.selectbox("Numeric column", num_cols, key="box_col")
plot_boxplot(df[col], col)
