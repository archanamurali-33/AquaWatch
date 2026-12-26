# AquaWatch – Intelligent Multi-Building Water Monitoring System

## Project Overview

AquaWatch is an ML-based water monitoring system designed to analyze water usage patterns across multiple buildings, identify unusual sensor behaviour, and predict potential water leakage.

The system combines Machine Learning, building-specific behaviour analysis, and an interactive Streamlit dashboard to support better water monitoring and decision-making.

**Note:** This project currently uses a synthetic dataset and simulated sensor readings. It is a prototype and is not connected to physical IoT devices.

## Key Features

- **Multi-Building Monitoring:** Monitor water usage across five buildings (B01–B05).
- **Leakage Prediction:** Predict Normal or Potential Leakage using a Weighted XGBoost classifier.
- **Building Behaviour Intelligence:** Compare sensor readings against individual building behaviour profiles to identify unusual readings.
- **Historical Analytics:** Analyze monthly water consumption and leakage trends.
- **Explainable AI:** Visualize the features that contribute most to the model's overall learning.
- **Prediction History:** Store, review, and download previous predictions.

## Project Uniqueness

### Building Behaviour Intelligence

AquaWatch goes beyond general leakage prediction by considering the individual behaviour of each building.

Each building has its own normal sensor behaviour profile. Sensor readings are compared against the corresponding building's profile to identify unusual patterns.

For example, water consumption that is normal for one building may be unusual for another.

This building-specific analysis provides an additional layer of monitoring alongside the ML-based leakage prediction.

## Dataset Information

- Total records: 43,800
- Number of buildings: 5
- Records per building: 8,760
- Monitoring period: One year of hourly synthetic readings
- Leakage records: 3,168
- Normal records: 40,632
- Leakage percentage: 7.23%

### Main Features

- Occupancy estimate
- Temperature
- Water pressure
- Flow rate
- Tank level
- Water consumption
- Timestamp
- Building ID
- Leakage status

## Machine Learning

The project explores multiple classification algorithms, including:

- Decision Tree
- Random Forest
- XGBoost
- Weighted XGBoost

### Selected Model: Weighted XGBoost

Weighted XGBoost was selected to improve the detection of the minority leakage class.

**Chronological test-set performance:**

| Metric | Leakage Class |
|---|---:|
| Precision | 0.83 |
| Recall | 0.77 |
| F1-score | 0.80 |

**Overall accuracy: 97%**

These results are based on the synthetic dataset and do not establish real-world performance.

## Dashboard Modules

1. Overview
2. Live Monitoring
3. Leakage Prediction
4. Building Analysis
5. Building Behaviour Intelligence
6. Historical Analytics
7. Explainable AI
8. Prediction History

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Streamlit
- Joblib

## Project Structure

```text
AquaWatch/
│
├── data/
│   ├── aquawatch_water_usage.csv
│   ├── aquawatch_water_usage_with_anomalies.csv
│   ├── building_behaviour_profiles.csv
│   └── prediction_history.csv
│
├── models/
│   └── aquawatch_weighted_xgboost.joblib
│
├── pages/
│
├── app.py
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd AquaWatch
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

## Future Enhancements

- Integration with real-time IoT water sensors.
- Continuous sensor data collection.
- Real-time anomaly detection.
- Historical-only baseline calculation for building behaviour.
- Improved leakage detection using real-world datasets.

## Project Status

Developed as a Machine Learning and Data Science portfolio project using synthetic water-monitoring data.