import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import cross_val_score

from utils import require_data

st.header("Evaluation", text_alignment="center")
require_data()

if "split" not in st.session_state or not st.session_state.get("models"):
    st.warning("Train at least one model first.")
    st.stop()

X_train, X_test, y_train, y_test = st.session_state["split"]
models = st.session_state["models"]

# ---------------- Comparison table of all trained models -------------
st.subheader("Comparison of the trained models :")
rows = []
for name, m in models.items():
    y_pred = m.predict(X_test)
    rows.append({
        "Model": name,
        "Accuracy (test)": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "F1-score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "Accuracy (train)": accuracy_score(y_train, m.predict(X_train)),
    })
results = pd.DataFrame(rows).set_index("Model").round(4)
st.dataframe(results.style.highlight_max(axis=0, color="#1f5f3f"))

fig, ax = plt.subplots(figsize=(8, 4))
results[["Accuracy (test)", "Precision", "Recall", "F1-score"]].plot(
    kind="bar", ax=ax, edgecolor="black")
ax.set_ylim(0, 1)
ax.set_ylabel("Score")
plt.xticks(rotation=0)
st.pyplot(fig)
plt.close(fig)
st.divider()

# ------------------- Detailed results of one model -------------------
st.subheader("Detailed results :")
name = st.selectbox("Model", list(models.keys()),
                    index=list(models.keys()).index(
                        st.session_state.get("last_model", list(models.keys())[0])),
                    key="eval_model")
model = models[name]
y_pred = model.predict(X_test)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}")
c2.metric(
    "Precision", f"{precision_score(y_test, y_pred, average='weighted', zero_division=0):.3f}")
c3.metric(
    "Recall", f"{recall_score(y_test, y_pred, average='weighted', zero_division=0):.3f}")
c4.metric(
    "F1-score", f"{f1_score(y_test, y_pred, average='weighted', zero_division=0):.3f}")

# Confusion matrix
labels = list(model.classes_)
cm = confusion_matrix(y_test, y_pred, labels=labels)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels, ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"Confusion matrix - {name}")
st.pyplot(fig)
plt.close(fig)

# Per-class report
st.write("Report per class:")
report = classification_report(
    y_test, y_pred, output_dict=True, zero_division=0)
st.dataframe(pd.DataFrame(report).T.round(3))
st.divider()

# --------------------- Cross-validation -----------------------------
st.subheader("Cross-validation :")
folds = st.slider("Number of folds", 3, 10, 5, key="cv_folds")
if st.button("Run cross-validation", key="cv_btn"):
    try:
        with st.spinner("Computing..."):
            scores = cross_val_score(
                model, X_train, y_train, cv=folds, scoring="accuracy")
        st.write("Accuracy per fold:", scores.round(3).tolist())
        st.write(f"Mean: **{scores.mean():.3f}** (± {scores.std():.3f})")
    except ValueError as e:
        st.error(f"Cross-validation failed: {e}")
