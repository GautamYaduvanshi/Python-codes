import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


st.set_page_config(page_title="Internship Live Demo", layout="wide")
st.title("Internship Data Science Live Demo")
st.caption("Data Cleaning + EDA + Predictive Modeling + Live Prediction")

st.markdown("### Internship Task Mapping")
c1, c2, c3 = st.columns(3)
with c1:
    st.success("**1) Data Cleaning & Visualization**\n\nSections: Upload + Cleaning + EDA")
with c2:
    st.success("**2) Predictive Modeling**\n\nSections: Model Training + Results")
with c3:
    st.success("**3) EDA Project**\n\nSections: Summary Stats + Correlation + Charts")

uploaded = st.file_uploader("Upload CSV dataset", type=["csv"])

if uploaded is None:
    st.info("Tip: Use sample file at /home/runner/work/Python-Codes/Python-Codes/data/internship_demo_dataset.csv")
    st.stop()

raw_df = pd.read_csv(uploaded)
st.subheader("A) Raw Dataset Preview")
st.dataframe(raw_df.head(20), use_container_width=True)

st.subheader("B) Data Cleaning")
col1, col2 = st.columns(2)
with col1:
    missing_counts = raw_df.isna().sum().rename("missing_count")
    st.write("Missing values by column")
    st.dataframe(missing_counts.to_frame(), use_container_width=True)
with col2:
    duplicate_count = int(raw_df.duplicated().sum())
    st.metric("Duplicate rows", duplicate_count)

clean_df = raw_df.copy()
rows_before = len(clean_df)
clean_df = clean_df.drop_duplicates()
rows_after = len(clean_df)

for col in clean_df.columns:
    if clean_df[col].isna().sum() == 0:
        continue
    if pd.api.types.is_numeric_dtype(clean_df[col]):
        clean_df[col] = clean_df[col].fillna(clean_df[col].median())
    else:
        mode_values = clean_df[col].mode(dropna=True)
        fill_value = mode_values.iloc[0] if not mode_values.empty else "Unknown"
        clean_df[col] = clean_df[col].fillna(fill_value)

st.write(f"Rows before cleaning: **{rows_before}** | after duplicate removal: **{rows_after}**")
st.write("Cleaned dataset preview")
st.dataframe(clean_df.head(20), use_container_width=True)

st.subheader("C) EDA & Auto Charts")
st.write("Summary statistics")
st.dataframe(clean_df.describe(include="all").transpose(), use_container_width=True)

numeric_cols = clean_df.select_dtypes(include=np.number).columns.tolist()
if len(numeric_cols) >= 1:
    left, right = st.columns(2)
    with left:
        hist_col = st.selectbox("Histogram column", numeric_cols, key="hist_col")
        fig1, ax1 = plt.subplots()
        sns.histplot(clean_df[hist_col], kde=True, ax=ax1)
        ax1.set_title(f"Distribution of {hist_col}")
        st.pyplot(fig1)
    with right:
        bar_col = st.selectbox("Bar chart column", numeric_cols, key="bar_col")
        fig2, ax2 = plt.subplots()
        clean_df[bar_col].head(15).plot(kind="bar", ax=ax2)
        ax2.set_title(f"Top values of {bar_col}")
        ax2.set_xlabel("Row Index")
        st.pyplot(fig2)

if len(numeric_cols) >= 2:
    scatter_x = st.selectbox("Scatter X-axis", numeric_cols, key="scatter_x")
    scatter_y = st.selectbox("Scatter Y-axis", numeric_cols, index=1, key="scatter_y")
    fig3, ax3 = plt.subplots()
    sns.scatterplot(data=clean_df, x=scatter_x, y=scatter_y, ax=ax3)
    st.pyplot(fig3)

    st.write("Correlation heatmap")
    fig4, ax4 = plt.subplots(figsize=(8, 4))
    sns.heatmap(clean_df[numeric_cols].corr(), annot=True, cmap="Blues", ax=ax4)
    st.pyplot(fig4)

st.subheader("D) Model Training")
if clean_df.shape[1] < 2:
    st.error("Need at least one feature column and one target column.")
    st.stop()

default_target_index = len(clean_df.columns) - 1
target_col = st.selectbox("Select target column", clean_df.columns, index=default_target_index)

X = clean_df.drop(columns=[target_col])
y = clean_df[target_col]

if y.nunique() < 2:
    st.error("Target column must have at least 2 classes for classification.")
    st.stop()

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y.astype(str))

numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = [c for c in X.columns if c not in numeric_features]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]),
            numeric_features,
        ),
        (
            "cat",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            categorical_features,
        ),
    ]
)

model_name = st.selectbox("Choose model", ["Decision Tree", "Random Forest"])
if model_name == "Decision Tree":
    model = DecisionTreeClassifier(random_state=42)
else:
    model = RandomForestClassifier(n_estimators=200, random_state=42)


test_size = st.slider("Test size", min_value=0.1, max_value=0.4, value=0.2, step=0.05)

if st.button("Train model"):
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)

    st.session_state["trained_pipeline"] = pipeline
    st.session_state["feature_columns"] = X.columns.tolist()
    st.session_state["label_encoder"] = label_encoder

    st.subheader("E) Model Results")
    st.metric("Accuracy", f"{acc:.2%}")
    st.write("Confusion Matrix")
    st.dataframe(pd.DataFrame(cm), use_container_width=True)

if "trained_pipeline" in st.session_state:
    st.subheader("F) Live Prediction")
    st.write("Enter values and click Predict")

    user_input = {}
    for col in st.session_state["feature_columns"]:
        if pd.api.types.is_numeric_dtype(clean_df[col]):
            default_value = float(clean_df[col].median())
            user_input[col] = st.number_input(col, value=default_value)
        else:
            options = sorted(clean_df[col].astype(str).unique().tolist())
            user_input[col] = st.selectbox(col, options)

    if st.button("Predict"):
        input_df = pd.DataFrame([user_input])
        pred_encoded = st.session_state["trained_pipeline"].predict(input_df)[0]
        pred_label = st.session_state["label_encoder"].inverse_transform([pred_encoded])[0]
        st.success(f"Predicted outcome: **{pred_label}**")
