import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from utils import require_data

st.header("Prediction", text_alignment="center")
df = require_data()

if "split" not in st.session_state or not st.session_state.get("models"):
    st.warning("Train at least one model first (page 4).")
    st.stop()

models = st.session_state["models"]
X_train, X_test, y_train, y_test = st.session_state["split"]
target = y_train.name
feature_columns = list(X_train.columns)

encoders = st.session_state.get("encoders", {})
scaler = st.session_state.get("scaler")
scaled_cols = st.session_state.get("scaled_cols", [])

name = st.selectbox("Model", list(models.keys()), key="pred_model")
model = models[name]

# ---------- Form built from the raw dataset ----------
st.subheader("Enter the values of the new instance :")
features = [c for c in df.columns if c != target]

with st.form("pred_form"):
    values = {}
    ui = st.columns(3)
    for i, c in enumerate(features):
        box = ui[i % 3]
        if pd.api.types.is_numeric_dtype(df[c]):
            data = df[c].dropna()
            hint = f"Range in the data: {data.min()} to {data.max()}"
            if pd.api.types.is_integer_dtype(df[c]):
                values[c] = box.number_input(c, value=int(data.median()),
                                             step=1, help=hint, key=f"pred_{c}")
            else:
                values[c] = box.number_input(c, value=float(data.median()),
                                             help=hint, key=f"pred_{c}")
        else:
            options = sorted(df[c].dropna().astype(str).unique())
            values[c] = box.selectbox(c, options, key=f"pred_{c}")
    submitted = st.form_submit_button("Predict")

# ---------- Same preprocessing as the training data ----------
if submitted:
    row = pd.DataFrame([values])

    # 1. Encoding
    onehot_cols = []
    for c, (kind, info) in encoders.items():
        if c not in row.columns:
            continue
        if kind == "label":
            row[c] = row[c].astype(str).map(info).fillna(-1).astype(int)
        else:
            onehot_cols.append(c)
    if onehot_cols:
        row = pd.get_dummies(row, columns=onehot_cols, dtype=int)

    # 2. Same columns, same order as X_train
    row = row.reindex(columns=feature_columns, fill_value=0)

    # 3. Scaling with the scaler fitted on the training set
    if scaler is not None and scaled_cols:
        row[scaled_cols] = scaler.transform(row[scaled_cols].astype(float))

    # 4. Prediction
    pred = model.predict(row)[0]
    st.success(f"Predicted class for '{target}': **{pred}**")

    if hasattr(model, "predict_proba"):
        proba = pd.Series(model.predict_proba(row)[
                          0], index=model.classes_)
        fig, ax = plt.subplots(figsize=(5, 3))
        proba.plot(kind="bar", ax=ax, edgecolor="black")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Probability")
        plt.xticks(rotation=0)
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Processed input sent to the model"):
        st.dataframe(row)
