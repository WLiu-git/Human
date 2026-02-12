import time
import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score
)

# ---------------------------
# Helpers
# ---------------------------
def detect_task_type(y: pd.Series) -> str:
    """Heuristic: decide classification vs regression."""
    y_no_na = y.dropna()
    if y_no_na.empty:
        return "classification"

    if y_no_na.dtype == "object" or str(y_no_na.dtype).startswith("category") or str(y_no_na.dtype) == "bool":
        return "classification"

    # numeric target: small number of unique values often means classification (e.g., 0/1/2)
    unique_count = y_no_na.nunique()
    unique_ratio = unique_count / max(len(y_no_na), 1)
    if unique_count <= 20 and unique_ratio < 0.2:
        return "classification"

    return "regression"


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop"
    )
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer, X: pd.DataFrame) -> list[str]:
    """Best-effort feature name extraction after one-hot encoding."""
    names = []

    # numeric
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    names.extend(num_cols)

    # categorical (one-hot)
    cat_cols = [c for c in X.columns if c not in num_cols]
    try:
        ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        cat_names = ohe.get_feature_names_out(cat_cols).tolist()
        names.extend(cat_names)
    except Exception:
        # fallback: just raw names
        names.extend(cat_cols)

    return names


def plot_confusion(cm: np.ndarray, labels: list[str]):
    fig, ax = plt.subplots()
    ax.imshow(cm)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    # text in cells
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.tight_layout()
    return fig


def plot_pred_vs_actual(y_true: np.ndarray, y_pred: np.ndarray):
    fig, ax = plt.subplots()
    ax.scatter(y_true, y_pred)
    ax.set_title("Predicted vs Actual")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    fig.tight_layout()
    return fig


def explain_best_model(best_pipeline: Pipeline, preprocessor: ColumnTransformer, X_train: pd.DataFrame, model_name: str):
    """
    Return a dataframe of feature importance / coefficients (top 15).
    Works for tree models with feature_importances_ and linear models with coef_.
    """
    model = best_pipeline.named_steps["model"]
    feature_names = get_feature_names(preprocessor, X_train)

    values = None
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        # binary or regression -> shape (n_features,) or (1, n_features)
        if coef.ndim == 2:
            coef = coef[0]
        values = np.abs(coef)

    if values is None:
        return None

    # align lengths safely
    n = min(len(feature_names), len(values))
    df_imp = pd.DataFrame({
        "feature": feature_names[:n],
        "importance": values[:n]
    }).sort_values("importance", ascending=False).head(15)

    df_imp.insert(0, "model", model_name)
    return df_imp


# ---------------------------
# UI
# ---------------------------
st.set_page_config(page_title="Human-Centered AutoML (Streamlit)", layout="wide")

st.title("Human-Centered AutoML App (Streamlit)")
st.info("Step 1) Upload a CSV  •  Step 2) Choose a target  •  Step 3) Run 3+ models and compare results")

uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded is None:
    st.write("Upload a dataset to begin.")
    st.stop()

# Read CSV
try:
    df = pd.read_csv(uploaded)
except Exception:
    st.error("We couldn’t read this file. Please check delimiter/encoding and try again.")
    st.stop()

if df.empty:
    st.error("This file appears to be empty.")
    st.stop()

# Preview + summary
st.subheader("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Rows", df.shape[0])
with col2:
    st.metric("Columns", df.shape[1])
with col3:
    st.metric("Missing Cells", int(df.isna().sum().sum()))

st.subheader("Choose Target Column")
target_col = st.selectbox("Select the target (label) column", df.columns.tolist())

y = df[target_col]
X = df.drop(columns=[target_col])

# basic validation
if y.isna().mean() > 0.3:
    st.warning("Target column has many missing values. Results may be unreliable.")

auto_task = detect_task_type(y)
task = st.radio(
    "Detected task type (you can override):",
    ["classification", "regression"],
    index=0 if auto_task == "classification" else 1,
    horizontal=True
)

st.write(f"**Task meaning:** Classification predicts categories. Regression predicts numbers.")

# Advanced options
with st.expander("Advanced options (optional)"):
    test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
    seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)

# Run button
ready = (X.shape[1] > 0)
run = st.button("Run AutoML", disabled=not ready)

if not run:
    st.stop()

# Train/test split
y_clean = y.copy()
X_clean = X.copy()

# For simplicity, drop rows where target is missing
mask = ~y_clean.isna()
X_clean = X_clean.loc[mask].reset_index(drop=True)
y_clean = y_clean.loc[mask].reset_index(drop=True)

if len(y_clean) < 30:
    st.warning("Very small dataset after removing missing targets. Results may be unstable.")

if task == "classification":
    # stratify only if enough classes
    stratify = y_clean if y_clean.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y_clean, test_size=test_size, random_state=int(seed), stratify=stratify
    )
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y_clean, test_size=test_size, random_state=int(seed)
    )

preprocessor = build_preprocessor(X_train)

# Models
if task == "classification":
    models = [
        ("Logistic Regression", LogisticRegression(max_iter=1000)),
        ("Random Forest", RandomForestClassifier(n_estimators=300, random_state=int(seed))),
        ("HistGradientBoosting", HistGradientBoostingClassifier(random_state=int(seed))),
    ]
else:
    models = [
        ("Ridge Regression", Ridge(random_state=int(seed))),
        ("Random Forest Regressor", RandomForestRegressor(n_estimators=300, random_state=int(seed))),
        ("HistGradientBoosting Regressor", HistGradientBoostingRegressor(random_state=int(seed))),
    ]

st.subheader("Training Progress")
progress = st.progress(0)
status_box = st.empty()

results = []
pipelines = {}

for i, (name, model) in enumerate(models, start=1):
    status_box.write(f"Training model {i}/{len(models)}: **{name}** ...")
    start = time.time()

    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model)
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    elapsed = time.time() - start

    if task == "classification":
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        results.append({
            "model": name,
            "accuracy": acc,
            "f1_weighted": f1,
            "train_time_sec": elapsed
        })
    else:
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        results.append({
            "model": name,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "train_time_sec": elapsed
        })

    pipelines[name] = pipe
    progress.progress(int(i / len(models) * 100))

status_box.success("Done training! See results below.")

results_df = pd.DataFrame(results)

# Pick best model
if task == "classification":
    best_row = results_df.sort_values(["f1_weighted", "accuracy"], ascending=False).iloc[0]
    best_metric_name = "f1_weighted"
else:
    best_row = results_df.sort_values(["rmse"], ascending=True).iloc[0]
    best_metric_name = "rmse"

best_model_name = best_row["model"]
best_pipe = pipelines[best_model_name]

st.subheader("Results")
st.success(f"Best model: **{best_model_name}**  |  Key metric ({best_metric_name}): **{best_row[best_metric_name]:.4f}**")

st.write("### Model Leaderboard")
if task == "classification":
    show_cols = ["model", "accuracy", "f1_weighted", "train_time_sec"]
else:
    show_cols = ["model", "rmse", "mae", "r2", "train_time_sec"]

st.dataframe(results_df[show_cols].sort_values(show_cols[1], ascending=(task == "regression")), use_container_width=True)

# Charts + explanation
left, right = st.columns([1, 1])

with left:
    st.write("### Key Chart")
    if task == "classification":
        cm = confusion_matrix(y_test, best_pipe.predict(X_test))
        labels = [str(x) for x in sorted(pd.Series(y_test).unique())]
        fig = plot_confusion(cm, labels)
        st.pyplot(fig)
    else:
        y_pred_best = best_pipe.predict(X_test)
        fig = plot_pred_vs_actual(np.array(y_test), np.array(y_pred_best))
        st.pyplot(fig)

with right:
    st.write("### Explain the Best Model")
    preprocessor_fitted = best_pipe.named_steps["preprocess"]
    imp_df = explain_best_model(best_pipe, preprocessor_fitted, X_train, best_model_name)

    if imp_df is None:
        st.write("Feature importance is not available for this model.")
    else:
        st.dataframe(imp_df, use_container_width=True)
        st.write("**Plain-language summary:** The table above shows which input features had the strongest influence in the best model (top 15).")

# Downloads
st.write("### Download Outputs")
y_pred_best = best_pipe.predict(X_test)
out_df = pd.DataFrame({
    "y_true": y_test,
    "y_pred": y_pred_best
})

csv_bytes = out_df.to_csv(index=False).encode("utf-8")
st.download_button("Download predictions (CSV)", data=csv_bytes, file_name="predictions.csv", mime="text/csv")

report_text = io.StringIO()
report_text.write("AutoML Results Report\n")
report_text.write(f"Best model: {best_model_name}\n\n")
report_text.write(results_df.to_string(index=False))
st.download_button("Download results report (TXT)", data=report_text.getvalue().encode("utf-8"),
                   file_name="results_report.txt", mime="text/plain")
