
import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime, date, time


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AquaWatch",
    page_icon="💧",
    layout="wide"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
    color: white;
}
[data-testid="stSidebar"] {
    background-color: #151b26;
}
div[data-testid="stMetric"] {
    background-color: #192333;
    padding: 15px;
    border-radius: 10px;
}
h1, h2, h3 {
    color: #55c2e8;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# FILE PATHS
# ==========================================

DATA_FILE = "data/aquawatch_water_usage_with_anomalies.csv"
PROFILE_FILE = "data/building_behaviour_profiles.csv"
MODEL_FILE = "models/aquawatch_weighted_xgboost.joblib"
HISTORY_FILE = "data/prediction_history.csv"

BUILDINGS = ["B01", "B02", "B03", "B04", "B05"]


# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)


@st.cache_data
def load_building_profiles():
    return pd.read_csv(
        PROFILE_FILE,
        header=[0, 1],
        index_col=0
    )


@st.cache_resource
def load_model():
    saved_model = joblib.load(MODEL_FILE)

    return (
        saved_model["model"],
        saved_model["feature_columns"]
    )


df = load_data()
building_profiles = load_building_profiles()
model, feature_columns = load_model()


# ==========================================
# PREDICTION HISTORY FUNCTIONS
# ==========================================

def load_prediction_history():

    if os.path.exists(HISTORY_FILE):
        return pd.read_csv(HISTORY_FILE)

    return pd.DataFrame(columns=[
        "Date",
        "Building",
        "Normal Probability",
        "Leakage Probability",
        "Prediction"
    ])


def save_prediction(record):

    history = load_prediction_history()

    new_record = pd.DataFrame([record])

    history = pd.concat(
        [history, new_record],
        ignore_index=True
    )

    history.to_csv(
        HISTORY_FILE,
        index=False
    )


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("💧 AquaWatch")

st.sidebar.caption(
    "Intelligent Multi-Building Water Monitoring System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Live Monitoring",
        "Leakage Prediction",
        "Building Analysis",
        "Building Behaviour Intelligence",
        "Historical Analytics",
        "Explainable AI",
        "Prediction History"
    ]
)


# ==========================================
# OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.title("💧 AquaWatch Dashboard")

    st.write(
        "Monitor water usage, identify unusual behaviour, "
        "and predict potential leakage across multiple buildings."
    )

    st.divider()

    total_records = len(df)
    total_buildings = df["building_id"].nunique()

    total_consumption = df[
        "water_consumption_liters"
    ].sum()

    leakage_records = (
        df["leak_status"] == 1
    ).sum()

    leakage_percentage = (
        leakage_records / total_records
    ) * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Buildings", total_buildings)
    col2.metric("Total Records", f"{total_records:,}")
    col3.metric("Leakage Records", f"{leakage_records:,}")
    col4.metric("Leakage Percentage", f"{leakage_percentage:.2f}%")

    st.divider()

    st.subheader("Water Consumption Overview")

    st.metric(
        "Total Water Consumption",
        f"{total_consumption:,.2f} Litres"
    )

    st.subheader("Building Overview")

    building_summary = df.groupby(
        "building_id"
    ).agg(
        Total_Records=("leak_status", "count"),
        Normal_Records=("leak_status", lambda x: (x == 0).sum()),
        Leakage_Records=("leak_status", lambda x: (x == 1).sum()),
        Average_Consumption=("water_consumption_liters", "mean")
    ).reset_index()

    building_summary["Leakage_Percentage"] = (
        building_summary["Leakage_Records"]
        / building_summary["Total_Records"]
    ) * 100

    st.dataframe(
        building_summary.round(2),
        use_container_width=True
    )

    st.divider()

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.caption(
        "The dataset contains synthetic water-monitoring records "
        "used for project development and model evaluation."
    )


# ==========================================
# LIVE MONITORING PAGE
# ==========================================

elif page == "Live Monitoring":

    st.title("📡 Live Monitoring")

    st.write(
        "View the latest available sensor records for each building."
    )

    st.info(
        "This prototype displays the latest records from the dataset. "
        "It is not connected to physical IoT sensors."
    )

    selected_building = st.selectbox(
        "Select Building",
        BUILDINGS
    )

    building_data = df[
        df["building_id"] == selected_building
    ].copy()

    building_data["timestamp"] = pd.to_datetime(
        building_data["timestamp"],
        errors="coerce"
    )

    building_data = building_data.dropna(
        subset=["timestamp"]
    ).sort_values(
        "timestamp",
        ascending=False
    )

    if building_data.empty:

        st.warning("No records are available for this building.")

    else:

        latest = building_data.iloc[0]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Water Pressure",
            f"{latest['water_pressure_bar']:.2f} bar"
        )

        col2.metric(
            "Flow Rate",
            f"{latest['flow_rate_lps']:.2f} LPS"
        )

        col3.metric(
            "Water Consumption",
            f"{latest['water_consumption_liters']:.2f} L"
        )

        col4.metric(
            "Tank Level",
            f"{latest['tank_level_percent']:.2f}%"
        )

        st.divider()

        st.subheader("Latest Sensor Records")

        st.dataframe(
            building_data.head(20),
            use_container_width=True
        )

        st.subheader("Recent Water Consumption")

        recent_data = building_data.head(24).sort_values(
            "timestamp"
        )

        st.line_chart(
            recent_data.set_index("timestamp")[
                "water_consumption_liters"
            ]
        )


# ==========================================
# LEAKAGE PREDICTION PAGE
# ==========================================

elif page == "Leakage Prediction":

    st.title("🔍 Leakage Prediction")

    st.write(
        "Enter sensor readings to estimate the probability "
        "of normal water usage or potential leakage."
    )

    st.divider()

    selected_building = st.selectbox(
        "Select Building",
        BUILDINGS
    )

    col1, col2 = st.columns(2)

    with col1:

        occupancy = st.number_input(
            "Occupancy Estimate",
            min_value=0,
            max_value=1000,
            value=50
        )

        temperature = st.number_input(
            "Temperature (°C)",
            value=28.0
        )

        pressure = st.number_input(
            "Water Pressure (bar)",
            min_value=0.0,
            value=3.2
        )

    with col2:

        flow = st.number_input(
            "Flow Rate (LPS)",
            min_value=0.0,
            value=1.0
        )

        tank = st.number_input(
            "Tank Level (%)",
            min_value=0.0,
            max_value=100.0,
            value=80.0
        )

        consumption = st.number_input(
            "Water Consumption (Litres)",
            min_value=0.0,
            value=1000.0
        )

    selected_date = st.date_input(
        "Date",
        value=date.today()
    )

    selected_time = st.time_input(
        "Time",
        value=time(12, 0)
    )

    if st.button(
        "Predict Leakage",
        use_container_width=True
    ):

        prediction_datetime = datetime.combine(
            selected_date,
            selected_time
        )

        input_data = {
            "occupancy_estimate": occupancy,
            "temperature_c": temperature,
            "water_pressure_bar": pressure,
            "flow_rate_lps": flow,
            "tank_level_percent": tank,
            "water_consumption_liters": consumption,
            "hour": prediction_datetime.hour,
            "day": prediction_datetime.day,
            "month": prediction_datetime.month,
            "day_of_week": prediction_datetime.weekday(),
            "is_weekend": int(
                prediction_datetime.weekday() >= 5
            )
        }

        for building in BUILDINGS:

            input_data[
                f"building_id_{building}"
            ] = int(
                selected_building == building
            )

        input_df = pd.DataFrame([input_data])

        input_df = input_df.reindex(
            columns=feature_columns,
            fill_value=0
        )

        prediction = model.predict(input_df)[0]

        probabilities = model.predict_proba(input_df)[0]

        normal_probability = probabilities[0] * 100
        leakage_probability = probabilities[1] * 100

        st.divider()

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        col1.metric(
            "Normal Probability",
            f"{normal_probability:.2f}%"
        )

        col2.metric(
            "Leakage Probability",
            f"{leakage_probability:.2f}%"
        )

        st.subheader("Prediction Status")

        if prediction == 1:

            st.error("⚠️ Potential Leakage Detected!")

            status = "Potential Leakage"

        else:

            st.success("✅ Normal Water Usage")

            status = "Normal"

        record = {
            "Date": prediction_datetime.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "Building": selected_building,
            "Normal Probability": round(
                normal_probability, 2
            ),
            "Leakage Probability": round(
                leakage_probability, 2
            ),
            "Prediction": status
        }

        save_prediction(record)

        st.success(
            "Prediction saved successfully in Prediction History."
        )

        st.caption(
            "These are model-estimated probabilities based on "
            "synthetic training data. They do not confirm a "
            "physical water leak."
        )


# ==========================================
# BUILDING ANALYSIS PAGE
# ==========================================

elif page == "Building Analysis":

    st.title("🏢 Building Analysis")

    selected_building = st.selectbox(
        "Select Building",
        BUILDINGS
    )

    building_data = df[
        df["building_id"] == selected_building
    ]

    total_records = len(building_data)

    normal_records = (
        building_data["leak_status"] == 0
    ).sum()

    leakage_records = (
        building_data["leak_status"] == 1
    ).sum()

    leakage_percentage = (
        leakage_records / total_records
    ) * 100 if total_records else 0

    average_consumption = building_data[
        "water_consumption_liters"
    ].mean()

    average_pressure = building_data[
        "water_pressure_bar"
    ].mean()

    average_flow = building_data[
        "flow_rate_lps"
    ].mean()

    average_tank = building_data[
        "tank_level_percent"
    ].mean()

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total_records:,}")
    col2.metric("Normal Records", f"{normal_records:,}")
    col3.metric("Leakage Records", f"{leakage_records:,}")
    col4.metric("Leakage Percentage", f"{leakage_percentage:.2f}%")

    st.divider()

    st.subheader("Average Sensor Readings")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Consumption", f"{average_consumption:.2f} L")
    col2.metric("Pressure", f"{average_pressure:.2f} bar")
    col3.metric("Flow Rate", f"{average_flow:.2f} LPS")
    col4.metric("Tank Level", f"{average_tank:.2f}%")

    st.divider()

    st.subheader("Normal vs Leakage")

    status_summary = building_data.groupby(
        "leak_status"
    )[
        [
            "water_pressure_bar",
            "flow_rate_lps",
            "water_consumption_liters",
            "tank_level_percent"
        ]
    ].mean()

    status_summary.index = status_summary.index.map({
        0: "Normal",
        1: "Leakage"
    })

    st.dataframe(
        status_summary.round(2),
        use_container_width=True
    )

    st.bar_chart(status_summary)

    st.divider()

    st.subheader("Building-wise Leakage Comparison")

    comparison = df.groupby(
        "building_id"
    ).agg(
        Total_Records=("leak_status", "count"),
        Leakage_Records=("leak_status", lambda x: (x == 1).sum())
    )

    comparison["Leakage_Percentage"] = (
        comparison["Leakage_Records"]
        / comparison["Total_Records"]
    ) * 100

    st.bar_chart(
        comparison["Leakage_Percentage"]
    )

    st.dataframe(
        comparison.round(2),
        use_container_width=True
    )


# ==========================================
# BUILDING BEHAVIOUR INTELLIGENCE PAGE
# ==========================================

elif page == "Building Behaviour Intelligence":

    st.title("🧠 Building Behaviour Intelligence")

    st.write(
        "This feature studies the normal sensor behaviour "
        "of each building and identifies unusual readings "
        "compared with its own behaviour profile."
    )

    st.divider()

    selected_building = st.selectbox(
        "Select Building",
        BUILDINGS
    )

    building_data = df[
        df["building_id"] == selected_building
    ].copy()

    # --------------------------------------
    # NORMAL BEHAVIOUR PROFILE
    # --------------------------------------

    st.subheader("Normal Behaviour Profile")

    try:

        profile = building_profiles.loc[
            selected_building
        ]

        st.dataframe(
            profile.to_frame("Value"),
            use_container_width=True
        )

    except (KeyError, ValueError):

        st.warning(
            "The behaviour profile for this building "
            "could not be displayed."
        )

    st.divider()

    # --------------------------------------
    # FIND REASON COLUMN
    # --------------------------------------

    reason_columns = [
        column for column in building_data.columns
        if "reason" in column.lower()
    ]

    # Fallback in case the column name uses
    # unusual/anomaly instead of reason.

    if not reason_columns:

        reason_columns = [
            column for column in building_data.columns
            if "unusual" in column.lower()
            or "anomaly" in column.lower()
        ]

    st.subheader("Behaviour Analysis")

    if reason_columns:

        reason_column = reason_columns[0]

        reason_values = (
            building_data[reason_column]
            .fillna("No unusual readings")
            .astype(str)
            .str.strip()
        )

        normal_mask = (
            reason_values.str.lower()
            == "no unusual readings"
        )

        unusual_count = int((~normal_mask).sum())

        normal_count = int(normal_mask.sum())

        total_count = len(building_data)

        unusual_percentage = (
            unusual_count / total_count
        ) * 100 if total_count else 0

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Readings",
            f"{total_count:,}"
        )

        col2.metric(
            "Unusual Readings",
            f"{unusual_count:,}"
        )

        col3.metric(
            "Unusual Percentage",
            f"{unusual_percentage:.2f}%"
        )

        st.divider()

        st.subheader("Normal vs Unusual Readings")

        behaviour_summary = pd.Series({
            "Normal": normal_count,
            "Unusual": unusual_count
        })

        st.bar_chart(behaviour_summary)

        st.divider()

        st.subheader("Unusual Behaviour Reasons")

        reason_summary = (
            reason_values.value_counts()
        )

        st.dataframe(
            reason_summary.rename("Count"),
            use_container_width=True
        )

    else:

        st.warning(
            "No behaviour reason column was found in the dataset. "
            "Please check the dataset column names."
        )

    st.caption(
        "Unusual behaviour indicates deviation from a "
        "building's normal profile. It does not independently "
        "confirm leakage."
    )


# ==========================================
# HISTORICAL ANALYTICS PAGE
# ==========================================

elif page == "Historical Analytics":

    st.title("📊 Historical Analytics")

    st.write(
        "Explore historical water consumption and "
        "leakage patterns across buildings."
    )

    st.divider()

    building_options = ["All Buildings"] + BUILDINGS

    selected_building = st.selectbox(
        "Select Building",
        building_options
    )

    if selected_building == "All Buildings":

        history_data = df.copy()

    else:

        history_data = df[
            df["building_id"] == selected_building
        ].copy()

    history_data["timestamp"] = pd.to_datetime(
        history_data["timestamp"],
        errors="coerce"
    )

    history_data = history_data.dropna(
        subset=["timestamp"]
    )

    history_data["Month"] = (
        history_data["timestamp"]
        .dt.to_period("M")
        .astype(str)
    )

    monthly_summary = history_data.groupby(
        "Month"
    ).agg(
        Total_Consumption=(
            "water_consumption_liters",
            "sum"
        ),
        Total_Records=(
            "leak_status",
            "count"
        ),
        Normal_Records=(
            "leak_status",
            lambda x: (x == 0).sum()
        ),
        Leakage_Records=(
            "leak_status",
            lambda x: (x == 1).sum()
        )
    ).reset_index()

    monthly_summary["Leakage_Percentage"] = (
        monthly_summary["Leakage_Records"]
        / monthly_summary["Total_Records"]
    ) * 100

    st.subheader("Historical Overview")

    total_records = len(history_data)

    total_consumption = history_data[
        "water_consumption_liters"
    ].sum()

    leakage_records = (
        history_data["leak_status"] == 1
    ).sum()

    leakage_percentage = (
        leakage_records / total_records
    ) * 100 if total_records else 0

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total_records:,}")
    col2.metric("Total Consumption", f"{total_consumption:,.2f} L")
    col3.metric("Leakage Records", f"{leakage_records:,}")
    col4.metric("Leakage Percentage", f"{leakage_percentage:.2f}%")

    st.divider()

    st.subheader("Monthly Historical Summary")

    st.dataframe(
        monthly_summary.round(2),
        use_container_width=True
    )

    st.divider()

    st.subheader("Monthly Water Usage Trend")

    st.line_chart(
        monthly_summary.set_index("Month")[
            "Total_Consumption"
        ]
    )

    st.divider()

    st.subheader("Monthly Leakage Trend")

    st.line_chart(
        monthly_summary.set_index("Month")[
            "Leakage_Records"
        ]
    )

    st.divider()

    st.subheader("Normal vs Leakage - Monthly Comparison")

    st.bar_chart(
        monthly_summary.set_index("Month")[
            ["Normal_Records", "Leakage_Records"]
        ]
    )

    st.divider()

    st.subheader("Monthly Leakage Percentage")

    st.line_chart(
        monthly_summary.set_index("Month")[
            "Leakage_Percentage"
        ]
    )


# ==========================================
# EXPLAINABLE AI PAGE
# ==========================================

elif page == "Explainable AI":

    st.title("🧠 Explainable AI")

    st.write(
        "Understand which sensor features influence "
        "the trained XGBoost model's predictions."
    )

    st.divider()

    st.subheader("How does the model make decisions?")

    st.info(
        "AquaWatch uses an XGBoost model to identify potential "
        "water leakage. Feature importance helps us understand "
        "which input features were most useful to the model "
        "during training."
    )

    importance_values = model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_columns,
        "Importance": importance_values
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    importance_df["Importance (%)"] = (
        importance_df["Importance"] * 100
    )

    st.divider()

    st.subheader("Feature Importance Ranking")

    st.dataframe(
        importance_df[
            ["Feature", "Importance (%)"]
        ].round(2),
        use_container_width=True
    )

    st.divider()

    st.subheader("Feature Importance Chart")

    chart_data = importance_df.set_index("Feature")

    st.bar_chart(
        chart_data["Importance (%)"]
    )

    st.divider()

    st.subheader("Top 5 Important Features")

    top_features = importance_df.head(5)

    for _, row in top_features.iterrows():

        st.write(
            f"**{row['Feature']}** - "
            f"{row['Importance (%)']:.2f}%"
        )

    st.divider()

    st.subheader("Understanding the Results")

    st.write(
        "Features with higher importance values had a greater "
        "influence on the model's overall learning process."
    )

    st.warning(
        "Feature importance shows overall model reliance. "
        "It does not explain the exact reason for an individual "
        "prediction or prove that a sensor caused leakage."
    )

    st.caption(
        "Results are based on the trained XGBoost model "
        "and the synthetic training dataset."
    )


# ==========================================
# PREDICTION HISTORY PAGE
# ==========================================

elif page == "Prediction History":

    st.title("📋 Prediction History")

    st.write(
        "View all predictions made using the Leakage Prediction page."
    )

    st.info(
        "Prediction records are saved permanently in "
        "data/prediction_history.csv."
    )

    st.divider()

    history_df = load_prediction_history()

    if not history_df.empty:

        total_predictions = len(history_df)

        leakage_predictions = (
            history_df["Prediction"] == "Potential Leakage"
        ).sum()

        normal_predictions = (
            history_df["Prediction"] == "Normal"
        ).sum()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Predictions",
            total_predictions
        )

        col2.metric(
            "Normal Predictions",
            normal_predictions
        )

        col3.metric(
            "Potential Leakage Predictions",
            leakage_predictions
        )

        st.divider()

        st.subheader("All Prediction Records")

        st.dataframe(
            history_df,
            use_container_width=True
        )

        st.divider()

        st.subheader("Prediction Summary")

        prediction_counts = history_df[
            "Prediction"
        ].value_counts()

        st.bar_chart(prediction_counts)

        st.divider()

        st.download_button(
            "Download Prediction History CSV",
            data=history_df.to_csv(index=False),
            file_name="aquawatch_prediction_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        if st.button(
            "Clear Prediction History",
            use_container_width=True
        ):

            pd.DataFrame(columns=[
                "Date",
                "Building",
                "Normal Probability",
                "Leakage Probability",
                "Prediction"
            ]).to_csv(
                HISTORY_FILE,
                index=False
            )

            st.success("Prediction history cleared.")

            st.rerun()

    else:

        st.info(
            "No predictions have been recorded yet. "
            "Go to Leakage Prediction and make a prediction."
        )
