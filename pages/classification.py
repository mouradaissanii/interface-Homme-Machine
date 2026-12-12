import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree

from utils import require_data

st.header("Classification", text_alignment="center")
require_data()

# Guard: the split must exist
if "split" not in st.session_state:
    st.warning("Split the data first.")
    st.stop()

X_train, X_test, y_train, y_test = st.session_state["split"]

# Guard: the models need numbers and no missing values
non_numeric = [
    c for c in X_train.columns if not pd.api.types.is_numeric_dtype(X_train[c])]
if non_numeric:
    st.error(
        f"These columns are still text, encode them first: {non_numeric}")
    st.stop()
if X_train.isna().any().any():
    st.error("There are still missing values in the features, handle them first.")
    st.stop()

st.write(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows | "
         f"Features: {X_train.shape[1]}")

algo = st.selectbox(
    "Algorithm",
    ["KNN", "Naive Bayes", "Decision tree C4.5", "Decision tree CART"],
    key="algo"
)

# Parameters for the chosen algorithm
if algo == "KNN":
    k = st.slider("k (number of neighbors)", 1, 25, 5, key="knn_k")
    metric = st.selectbox(
        "Distance", ["euclidean", "manhattan"], key="knn_metric")
    model = KNeighborsClassifier(n_neighbors=k, metric=metric)

elif algo == "Naive Bayes":
    nb_type = st.selectbox(
        "Naive Bayes type",
        ["GaussianNB", "MultinomialNB", "BernoulliNB", "CategoricalNB"],
        key="nb_type"
    )

    if nb_type == "GaussianNB":
        st.caption(
            "For continuous features (assumes a normal distribution).")
        model = GaussianNB()
    else:
        alpha = st.slider("alpha (Laplace smoothing)",
                          0.0, 5.0, 1.0, 0.1, key="nb_alpha")

        if nb_type in ("MultinomialNB", "CategoricalNB") and (X_train < 0).any().any():
            st.error(f"{nb_type} needs non-negative values. Use Min-Max scaling "
                     "instead of standardization, or no scaling.")
            st.stop()

        if nb_type == "MultinomialNB":
            model = MultinomialNB(alpha=alpha)
        elif nb_type == "BernoulliNB":
            model = BernoulliNB(alpha=alpha)
        else:  # CategoricalNB (was missing in the original code -> NameError)
            n_cats = pd.concat([X_train, X_test]).max(
            ).to_numpy().astype(int) + 1
            model = CategoricalNB(alpha=alpha, min_categories=n_cats)

else:
    criterion = "entropy" if algo == "Decision tree C4.5" else "gini"
    max_depth = st.slider("Max depth (0 = no limit)",
                          0, 20, 0, key="tree_depth")
    min_split = st.slider("Min samples to split", 2,
                          50, 2, key="tree_split")
    model = DecisionTreeClassifier(
        criterion=criterion,
        max_depth=None if max_depth == 0 else max_depth,
        min_samples_split=min_split,
        random_state=42
    )

if st.button("Train the model", key="train_btn"):
    with st.spinner("Training..."):
        model.fit(X_train, y_train)

    models = st.session_state.get("models", {})
    models[algo] = model
    st.session_state["models"] = models
    st.session_state["last_model"] = algo
    st.success(f"{algo} trained.")

# Show the tree of the last trained tree model
if algo.startswith("Decision tree") and algo in st.session_state.get("models", {}):
    if st.checkbox("Show the tree", key="show_tree"):
        fig, ax = plt.subplots(figsize=(14, 7))
        plot_tree(st.session_state["models"][algo],
                  feature_names=list(X_train.columns),
                  class_names=[
                      str(c) for c in st.session_state["models"][algo].classes_],
                  filled=True, max_depth=3, ax=ax)
        st.pyplot(fig)
        plt.close(fig)
