# ❄️ SnowCast: Snowfall Prediction with WWII Weather Data

This project aims to predict snowfall using weather data recorded during World War II (1940–1945).
At that time, heavy snowfall posed significant challenges for soldiers in terms of logistics, mobility, and battlefield
strategies.

The project involves data cleaning, preprocessing, and exploratory analysis, followed by the application of various
regression models (Linear, Polynomial, Ridge, Lasso, ElasticNet, Extra Trees, etc.) to evaluate the predictive power for
snowfall.

---

## 📝 Project Overview

The core of this project is a supervised machine learning task: regression analysis to predict the `Snowfall` amount.
The process begins with raw data from two different sources, which are then meticulously cleaned, merged, and prepared
for modeling. The project explores several regression algorithms, including linear models, tree-based ensembles, and
regularized models, to identify the most effective one. A special focus is placed on addressing common data science
challenges like missing data and multicollinearity to ensure the final model is both accurate and reliable.

---

## 🔑 Key Features

- **End-to-End Workflow:** The project demonstrates a full data science pipeline, from raw data to a final, validated
  model.
- **Intelligent Data Cleaning:** Handles various data quality issues, including missing values, incorrect data types,
  and non-numeric entries (`'T'` for trace amounts).
- **Feature Engineering:** Creates new, meaningful features like `TempRange` and `Season` to improve model performance.
- **Advanced Preprocessing:** Employs `StandardScaler` to standardize features and a custom function to handle
  multicollinearity, a critical step for preventing overfitting.
- **Model Variety:** Compares the performance of a wide range of regression models, including **Linear Regression**, *
  *Polynomial Regression**, **Lasso**, **Ridge**, and advanced ensemble methods like **ExtraTreesRegressor**.
- **Automated Model Selection:** Utilizes the `LazyRegressor` library for a quick, high-level comparison of multiple
  models to identify top candidates efficiently.
- **Performance Evaluation:** Quantifies model performance using standard metrics like **R-squared ($R^2$)**, **Mean
  Absolute Error (MAE)**, and **Root Mean Squared Error (RMSE)**.

---

## 📊 Data Visualization

![Heatmap](https://raw.githubusercontent.com/berkyarar/WWII-Snowfall-Prediction/main/Figure_2.png)

---
📂 Data Source

The datasets used in this project are based on historical weather records from the World War II era (1940–1945).

Summary of Weather.csv → Contains daily weather observations, including precipitation, temperature, snowfall, and other
meteorological variables.

Weather Station Locations.csv → Provides metadata about weather stations, such as geographical coordinates (latitude,
longitude) and elevation.

These datasets are publicly available and can be accessed here:

- 🌐 [Kaggle – World War II Weather Data](https://www.kaggle.com/datasets/smid80/weatherww2/data)

---

## 🚀 Getting Started

To run this project, you will need to have Python and the necessary libraries installed.
