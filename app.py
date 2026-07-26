import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


st.set_page_config(page_title="Internship Projects Live Demo", layout="wide")
st.title("📊 Internship Projects Live Demo Dashboard")
st.caption("Presentation-ready showcase for all 4 completed internship projects")


@st.cache_data
def data_cleaning_dataset() -> pd.DataFrame:
    np.random.seed(42)
    records = 120
    df = pd.DataFrame(
        {
            "day": pd.date_range("2026-01-01", periods=records, freq="D"),
            "sales": np.random.normal(500, 90, records).round(2),
            "ad_spend": np.random.normal(120, 30, records).round(2),
        }
    )
    missing_sales_idx = np.random.choice(records, 10, replace=False)
    missing_ads_idx = np.random.choice(records, 8, replace=False)
    outlier_idx = np.random.choice(records, 5, replace=False)
    df.loc[missing_sales_idx, "sales"] = np.nan
    df.loc[missing_ads_idx, "ad_spend"] = np.nan
    df.loc[outlier_idx, "sales"] = df["sales"].median() * 4
    return df


@st.cache_data
def ml_dataset():
    np.random.seed(21)
    size = 400
    X = pd.DataFrame(
        {
            "study_hours": np.random.uniform(1, 8, size),
            "attendance": np.random.uniform(50, 100, size),
            "assignments_completed": np.random.randint(3, 11, size),
        }
    )
    noise = np.random.normal(0, 5, size)
    y = (
        8 * X["study_hours"]
        + 0.5 * X["attendance"]
        + 2 * X["assignments_completed"]
        + noise
    )
    return X, y


def project_1_page() -> None:
    st.subheader("Project 1: Data Cleaning & Visualization")
    raw_df = data_cleaning_dataset()

    st.write("### Raw Dataset Preview")
    st.dataframe(raw_df.head(12), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.metric("Missing Sales", int(raw_df["sales"].isna().sum()))
    with right:
        st.metric("Missing Ad Spend", int(raw_df["ad_spend"].isna().sum()))

    cleaned_df = raw_df.copy()
    cleaned_df["sales"] = cleaned_df["sales"].fillna(cleaned_df["sales"].median())
    cleaned_df["ad_spend"] = cleaned_df["ad_spend"].fillna(cleaned_df["ad_spend"].median())

    q1, q3 = cleaned_df["sales"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    cleaned_df["sales"] = cleaned_df["sales"].clip(lower=lower, upper=upper)

    st.write("### Before vs After Cleaning")
    c1, c2 = st.columns(2)
    with c1:
        fig_before = px.histogram(raw_df, x="sales", nbins=30, title="Before Cleaning: Sales")
        st.plotly_chart(fig_before, use_container_width=True)
    with c2:
        fig_after = px.histogram(cleaned_df, x="sales", nbins=30, title="After Cleaning: Sales")
        st.plotly_chart(fig_after, use_container_width=True)

    st.write("### Cleaned Dataset Snapshot")
    st.dataframe(cleaned_df.head(12), use_container_width=True)


def project_2_page() -> None:
    st.subheader("Project 2: Predictive Modeling Using Machine Learning")
    X, y = ml_dataset()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(random_state=42, n_estimators=200)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("R² Score", f"{r2_score(y_test, preds):.3f}")
    with col2:
        st.metric("MAE", f"{mean_absolute_error(y_test, preds):.2f}")

    compare = pd.DataFrame({"Actual": y_test, "Predicted": preds})
    fig = px.scatter(compare, x="Actual", y="Predicted", title="Actual vs Predicted")
    fig.add_shape(
        type="line",
        x0=compare["Actual"].min(),
        y0=compare["Actual"].min(),
        x1=compare["Actual"].max(),
        y1=compare["Actual"].max(),
        line=dict(dash="dash"),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.write("### Live Prediction")
    a, b, c = st.columns(3)
    with a:
        study_hours = st.slider("Study Hours", 1.0, 8.0, 4.0, 0.1)
    with b:
        attendance = st.slider("Attendance (%)", 50.0, 100.0, 80.0, 1.0)
    with c:
        assignments = st.slider("Assignments Completed", 3, 10, 7, 1)

    sample = pd.DataFrame(
        [
            {
                "study_hours": study_hours,
                "attendance": attendance,
                "assignments_completed": assignments,
            }
        ]
    )
    live_pred = model.predict(sample)[0]
    st.success(f"Predicted Score: **{live_pred:.2f}**")


def project_3_page() -> None:
    st.subheader("Project 3: Exploratory Data Analysis (EDA)")
    np.random.seed(7)
    size = 250
    df = pd.DataFrame(
        {
            "age": np.random.randint(18, 60, size),
            "income_k": np.random.randint(20, 150, size),
            "spend_k": np.random.randint(5, 90, size),
            "satisfaction": np.random.randint(1, 11, size),
        }
    )

    st.write("### Summary Statistics")
    st.dataframe(df.describe().T, use_container_width=True)

    st.write("### Correlation Heatmap")
    corr = df.corr(numeric_only=True)
    heatmap = px.imshow(corr, text_auto=".2f", color_continuous_scale="Blues")
    st.plotly_chart(heatmap, use_container_width=True)

    l, r = st.columns(2)
    with l:
        st.plotly_chart(px.histogram(df, x="income_k", nbins=25, title="Income Distribution"), use_container_width=True)
    with r:
        st.plotly_chart(
            px.scatter(df, x="income_k", y="spend_k", color="satisfaction", title="Income vs Spend"),
            use_container_width=True,
        )


def project_4_page() -> None:
    st.subheader("Project 4: Real-world Data Project (Retail)")
    np.random.seed(10)
    dates = pd.date_range("2025-01-01", periods=365, freq="D")
    base = np.linspace(1000, 1500, len(dates))
    seasonal = 120 * np.sin(np.arange(len(dates)) * 2 * np.pi / 30)
    noise = np.random.normal(0, 70, len(dates))
    sales = base + seasonal + noise
    df = pd.DataFrame({"date": dates, "sales": sales})
    df["moving_avg_30"] = df["sales"].rolling(30).mean()
    df["month"] = df["date"].dt.to_period("M").astype(str)

    st.write("### Time-series Sales Analysis")
    line = px.line(df, x="date", y=["sales", "moving_avg_30"], title="Daily Sales with 30-Day Moving Average")
    st.plotly_chart(line, use_container_width=True)

    monthly = df.groupby("month", as_index=False)["sales"].sum()
    bar = px.bar(monthly, x="month", y="sales", title="Monthly Total Sales")
    st.plotly_chart(bar, use_container_width=True)

    metric_1, metric_2, metric_3 = st.columns(3)
    with metric_1:
        st.metric("Total Annual Sales", f"{df['sales'].sum():,.0f}")
    with metric_2:
        st.metric("Average Daily Sales", f"{df['sales'].mean():,.1f}")
    with metric_3:
        st.metric("Best Day Sales", f"{df['sales'].max():,.1f}")


pages = {
    "Project 1: Data Cleaning & Visualization": project_1_page,
    "Project 2: Predictive Modeling (ML)": project_2_page,
    "Project 3: Exploratory Data Analysis (EDA)": project_3_page,
    "Project 4: Real-world Data Project (Retail)": project_4_page,
}

selected = st.sidebar.radio("Choose a Project Demo", list(pages.keys()))
pages[selected]()
