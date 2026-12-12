import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from utils import get_cat_cols, get_num_cols, plot_boxplot, require_data

st.header("Preprocessing", text_alignment="center")
df = require_data()
num_cols = get_num_cols(df)
cat_cols = get_cat_cols(df)

st.subheader("Change a column type :")
column = st.selectbox("Column", df.columns)
column_type = st.selectbox(
    "New type", ["int64", "float64", "str"])

if st.button("Convert"):
    try:
        if column_type in ("int64", "float64"):
            # Remove quotes and spaces, then convert to numbers
            cleaned = df[column].astype(str).str.replace(
                '"', '').str.strip()
            converted = pd.to_numeric(cleaned, errors="coerce")

            n_failed = converted.isna().sum() - df[column].isna().sum()
            if n_failed > 0:
                st.warning(
                    f"{n_failed} value(s) could not be converted and became NaN")
            df[column] = converted
        else:
            df[column] = df[column].astype(column_type)

        st.session_state["df"] = df
        st.success(f"'{column}' converted to {column_type}")
        st.write("New Attributes type :", df.dtypes)
    except Exception as e:
        st.error(f"Conversion failed: {e}")
st.divider()

# --------------- Delete the incorrelent column ---------------------
st.subheader("Delete columns :")
cols_to_drop = st.multiselect(
    "Columns to delete :", df.columns, key="drop_cols")

if st.button("Delete selected columns") and cols_to_drop:
    df = df.drop(columns=cols_to_drop)
    st.session_state["df"] = df
    st.session_state["msg1"] = f"Deleted: {cols_to_drop}. New shape: {df.shape}"
    st.rerun()

if ("msg1" in st.session_state):
    st.success(st.session_state.pop("msg1"))
st.divider()

# -------------------- Duplicated rows --------------------------------
st.subheader("Duplicated rows :")
n_dup = df.duplicated().sum()
st.write("Number of duplicated rows:", n_dup)
if (n_dup > 0 and st.button("Remove duplicated rows")):
    df = df.drop_duplicates().reset_index(drop=True)
    st.session_state["df"] = df
    st.session_state["msg2"] = f"{n_dup} duplicated row(s) removed. New shape: {df.shape}"
    st.rerun()

if ("msg2" in st.session_state):
    st.success(st.session_state.pop("msg2"))
st.divider()

# ------------------ Fix categorical values -------------------------
st.subheader("Fix a categorical value :")
cat_cols = [
    c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
if cat_cols:
    fix_col = st.selectbox("Column", cat_cols, key="fix_col")
    wrong = st.selectbox("Value to replace",
                         df[fix_col].dropna().unique(), key="fix_wrong")
    right = st.text_input("New value", key="fix_right")

    if st.button("Replace value", key="fix_apply"):
        if right.strip() == "":
            st.warning("Enter the new value")
        else:
            n = (df[fix_col] == wrong).sum()
            df[fix_col] = df[fix_col].replace(wrong, right.strip())
            st.session_state["df"] = df
            st.session_state["msg3"] = f"{n} value(s) of '{wrong}' replaced with '{right.strip()}' in '{fix_col}'"
            st.rerun()
if ("msg3" in st.session_state):
    st.success(st.session_state.pop("msg3"))
st.divider()

# -------------------- Missing values ---------------------------------
st.subheader("Missing values :")
cols_with_na = df.columns[df.isna().any()].tolist()

if (cols_with_na):
    selected = st.multiselect(
        "Columns to treat", cols_with_na, default=cols_with_na)
    method = st.selectbox(
        "Method",
        ["Drop rows", "Drop columns", "Mean",
            "Median", "Mode"]
    )

    if (st.button("Apply")):
        try:
            if (method == "Drop rows"):
                df = df.dropna(subset=selected).reset_index(drop=True)

            elif (method == "Drop columns"):
                df = df.drop(columns=selected)

            elif (method in ("Mean", "Median")):
                numeric = [
                    c for c in selected if pd.api.types.is_numeric_dtype(df[c])]
                skipped = [c for c in selected if c not in numeric]
                for c in numeric:
                    if (method == "Mean"):
                        value = df[c].mean()
                    else:
                        value = df[c].median()
                    df[c] = df[c].fillna(value)
                if (skipped):
                    st.warning(f"Skipped non-numeric columns: {skipped}")

            elif (method == "Mode"):
                for c in selected:
                    df[c] = df[c].fillna(df[c].mode().iloc[0])

            st.session_state["df"] = df
            st.success(f"{method} applied. New shape: {df.shape}")
        except Exception as e:
            st.error(f"Failed: {e}")

# Show the result after the button
missing = df.isna().sum()
if (missing.sum() == 0):
    st.success("No missing values left")
else:
    st.write("Missing values per column:", missing[missing > 0])
st.divider()

# --------------------- Split data -------------------------------
st.header("Train/Test Split :")
target = st.selectbox("Target column", df.columns, key="target")
test_size = st.slider("Test size (%)", 10, 30, 20, key="test_size") / 100

if st.button("Split data"):
    X = df.drop(columns=[target])
    y = df[target]
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
    except ValueError:
        # stratify fails if a class has too few rows, or if y is continuous
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        st.warning(
            "Stratified split not possible, used a normal random split")

    st.session_state["split"] = (X_train, X_test, y_train, y_test)
    st.success(
        f"Train: {X_train.shape[0]} rows, Test: {X_test.shape[0]} rows")
st.divider()

# -------------------- Outliers  Treatment --------------------------
st.subheader("Outliers treatment :")
col = st.selectbox("Numeric column", num_cols, key="out_col")
method = st.selectbox(
    "Method",
    ["Remove rows", "Cap to bounds", "Replace by median"],
    key="out_method"
)
Q1 = df[col].quantile(0.25)
Q3 = df[col].quantile(0.75)
IQR = Q3 - Q1
low, high = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR

outliers = df[(df[col] < low) | (df[col] > high)]
st.write(f"Bounds: [{low:.2f}, {high:.2f}] - {len(outliers)} outlier(s)")
st.dataframe(outliers)

mask = (df[col] < low) | (df[col] > high)
st.write(
    f"Bounds: [{low:.2f}, {high:.2f}] - **{mask.sum()}** outlier(s) found")

if st.button("Apply", key="out_apply"):
    if method == "Remove rows":
        df = df[~mask].reset_index(drop=True)

    elif method == "Cap to bounds":
        df[col] = df[col].clip(lower=low, upper=high)

    elif method == "Replace by median":
        df.loc[mask, col] = df[col].median()

    st.session_state["df"] = df
    st.session_state["msg4"] = f"{method} applied to '{col}'. New shape: {df.shape}"
    st.rerun()

if ("msg4" in st.session_state):
    st.success(st.session_state.pop("msg4"))
st.divider()

# ------------------------ Display Box plots ----------------------------------
st.subheader("Box plot :")
col = st.selectbox("Numeric column", num_cols, key="box_col")
plot_boxplot(df[col], col)
st.divider()

# --------------- Normalisation/Standarisation --------------------
st.subheader("Scaling :")
if "split" not in st.session_state:
    st.info("Split the data first, then scale the numeric features.")
else:
    X_train, X_test, y_train, y_test = st.session_state["split"]
    scalable = [
        c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]

    cols = st.multiselect("Columns to scale", scalable, key="scale_cols")
    method = st.selectbox("Method",
                          ["Standardization (Z-score)",
                           "Normalization (Min-Max)"],
                          key="scale_method")

    if st.button("Apply scaling", key="scale_apply"):
        already = set(cols) & set(st.session_state.get("scaled_cols", []))
        if not cols:
            st.warning("Select at least one column")
        elif already:
            st.error(
                f"Already scaled: {sorted(already)}. Split again to start over.")
        elif X_train[cols].isna().any().any():
            st.error(
                "Handle the missing values first (scalers don't accept NaN)")
        else:
            scaler = StandardScaler() if method.startswith(
                "Standardization") else MinMaxScaler()

            X_train = X_train.copy()
            X_test = X_test.copy()
            X_train[cols] = scaler.fit_transform(
                X_train[cols].astype(float))
            X_test[cols] = scaler.transform(
                X_test[cols].astype(float))

            st.session_state["split"] = (X_train, X_test, y_train, y_test)
            st.session_state["scaler"] = scaler
            st.session_state["scaled_cols"] = cols
            st.session_state["msg"] = f"{method} applied to {len(cols)} column(s)"
            st.rerun()

    # Check the result (on the training set)
    if "scaled_cols" in st.session_state:
        st.write("Statistics of the scaled columns (train set):")
        st.write(X_train[st.session_state["scaled_cols"]]
                 .describe().T[["mean", "std", "min", "max"]].round(4))
st.divider()

# ----------------------- Encoding ------------------------------
st.subheader("Encoding :")
if "split" not in st.session_state:
    st.info("Split the data first, then encode the categorical features.")
else:
    X_train, X_test, y_train, y_test = st.session_state["split"]
    to_encode = [c for c in X_train.columns
                 if not pd.api.types.is_numeric_dtype(X_train[c])]

    if not to_encode:
        st.success("No categorical features left to encode")
    else:
        cols = st.multiselect("Columns to encode", to_encode,
                              default=to_encode, key="enc_cols")
        method = st.selectbox("Method", ["Label encoding", "One-Hot encoding"],
                              key="enc_method")

        if st.button("Apply encoding", key="enc_apply"):
            if not cols:
                st.warning("Select at least one column")
            else:
                X_train = X_train.copy()
                X_test = X_test.copy()
                encoders = st.session_state.get("encoders", {})

                if method == "Label encoding":
                    for c in cols:
                        classes = sorted(X_train[c].astype(
                            str).unique())  # learned on train
                        mapping = {v: i for i, v in enumerate(classes)}
                        X_train[c] = X_train[c].astype(str).map(mapping)
                        X_test[c] = X_test[c].astype(str).map(
                            mapping).fillna(-1).astype(int)
                        encoders[c] = ("label", mapping)
                else:
                    X_train = pd.get_dummies(
                        X_train, columns=cols, dtype=int)
                    X_test = pd.get_dummies(
                        X_test, columns=cols, dtype=int)
                    X_test = X_test.reindex(
                        columns=X_train.columns, fill_value=0)
                    for c in cols:
                        encoders[c] = ("onehot", None)

                st.session_state["split"] = (
                    X_train, X_test, y_train, y_test)
                st.session_state["encoders"] = encoders
                st.session_state["feature_columns"] = list(X_train.columns)
                # models were trained on old columns
                st.session_state.pop("models", None)
                st.session_state["msg5"] = f"{method} applied to {cols}. Features: {X_train.shape[1]}"
                st.rerun()

    if "msg5" in st.session_state:
        st.success(st.session_state.pop("msg5"))
