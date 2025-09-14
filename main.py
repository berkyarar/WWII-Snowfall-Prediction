import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Lasso
from sklearn.linear_model import Ridge
from sklearn.linear_model import ElasticNet
from sklearn.linear_model import LassoCV
from sklearn.linear_model import RidgeCV
from sklearn.linear_model import ElasticNetCV
from lazypredict.Supervised import LazyRegressor
from sklearn.svm import LinearSVR

# INVESTİGATE DATA

df = pd.read_csv("Summary of Weather.csv")
df_2 = pd.read_csv("Weather Station Locations.csv")
# print(df.head().to_string())
# print(df_2.head().to_string())
# print(df.columns)
# print(df.isnull().sum())
# print(df.info(max_cols=None))

# CLEAN AND Data Preprocessing

df.drop("WindGustSpd", axis=1, inplace=True)
# print(df.columns)
# print(df.isnull().sum())
# print(df[df["PoorWeather"].notnull()].to_string())

# print(df["PoorWeather"].unique())

df["PoorWeather"] = df["PoorWeather"].replace(r"\s+", "", regex=True)
# print(df["PoorWeather"].unique())


df["PoorWeather"] = df["PoorWeather"].replace(1.0, 1, regex=True)
# print(df["PoorWeather"].unique())
# print(df.isnull().sum())

df.dropna(subset=["Snowfall"], inplace=True)
# print(df.shape)
df.dropna(subset=["PRCP"], inplace=True)
df.dropna(subset=["MAX"], inplace=True)
df.dropna(subset=["MIN"], inplace=True)
df.dropna(subset=["MEA"], inplace=True)
# print(df.isnull().sum())

df.drop(["FT", "FB", "FTI", "ITH", "SD3", "RHX", "RVG", "WTE", "DR", "SPD", "PGT", "RHN", "SND"], axis=1, inplace=True)
print(df.isnull().sum())
print(df.shape)
print(df["PoorWeather"].unique())

# sns.histplot(data=df["PoorWeather"],kde=True)

# print(df.info(max_cols=None))
df["PoorWeather"] = df["PoorWeather"].astype(float)
# print(df.info(max_cols=None))
sns.histplot(data=df["PoorWeather"], kde=True)
# plt.show()

df["PoorWeather"] = df["PoorWeather"].fillna(df["PoorWeather"].mean())
# print(df.isnull().sum())

# print(df["TSHDSBRSGF"].unique())

df["TSHDSBRSGF"] = df["TSHDSBRSGF"].replace(r"\s+", "", regex=True)
# print(df["TSHDSBRSGF"].unique())

df["TSHDSBRSGF"] = df["TSHDSBRSGF"].replace(1.0, 1, regex=True)
# print(df["TSHDSBRSGF"].unique())

df["TSHDSBRSGF"] = df["TSHDSBRSGF"].astype(float)

df["TSHDSBRSGF"] = df["TSHDSBRSGF"].fillna(df["TSHDSBRSGF"].mean())
# print(df.isnull().sum())

print(df.info(max_cols=None))

print(df["Date"].unique())

df["Date"] = pd.to_datetime(df["Date"])
print(df["Date"].unique())

print(df.info(max_cols=None))
print(df.loc[[5, 6, 7, 8, 910, 15], "Date"])

print(df["Precip"].unique())
print(df[df["Precip"] == "T"])
print(df["Precip"].value_counts().to_string())

df["Precip"] = df["Precip"].replace("T", 0, regex=True)
df["Precip"] = df["Precip"].astype(float)
print(df.info(max_cols=None))

print(df["Snowfall"].unique())

df["Snowfall"] = df["Snowfall"].replace(0.0, "0", regex=True)
print(df["Snowfall"].value_counts().to_string())
print(df["Snowfall"].unique())

df["Snowfall"] = df["Snowfall"].replace("#VALUE!", np.nan)
print(df["Snowfall"].unique())

df["Snowfall"] = df["Snowfall"].astype(float)

print(df.info(max_cols=None))

df["PRCP"] = df["PRCP"].replace("T", 0, regex=True)
df["PRCP"] = df["PRCP"].astype(float)
print(df.info(max_cols=None))
print(df["PRCP"].unique())
print(df["Precip"].unique())
print((df["Precip"] == df["PRCP"]).all())

mask = df["Precip"] != df["PRCP"]
df_diff = df.loc[mask, ["Date", "Precip", "PRCP"]]
print(df_diff.head(20))

df["Precip Final Mean"] = df[["Precip", "PRCP"]].mean(axis=1)

print(df["Precip Final Mean"].value_counts().to_string())
print(df.info(max_cols=None))

print(df["SNF"].unique())
df["SNF"] = df["SNF"].replace(0.0, "0", regex=True)
df["SNF"] = df["SNF"].replace("T", 0, regex=True)
print(df["SNF"].unique())
print(df["SNF"].value_counts().to_string())
df["SNF"] = df["SNF"].astype(float)

df.dropna(subset=["Snowfall"], inplace=True)
print(df.info(max_cols=None))
print(df.isnull().sum())

sns.histplot(data=df["Precip"], kde=True)
# plt.show()

# data frame 2

print(df_2.info(max_cols=None))
print(df_2.isnull().sum())

print(df_2["LAT"].unique())

df_2["LAT"] = df_2["LAT"].replace(["N", "S"], ["+", "-"], regex=True)
print(df_2["LAT"].unique())

print(df_2["LON"].unique())
df_2["LON"] = df_2["LON"].replace(["E", "W"], ["+", "-"], regex=True)
print(df_2["LON"].unique())


# replace sign
def move_sign(value):
    if pd.isna(value):
        return None
    val = str(value).strip()
    if val.endswith("+"):
        return "+" + val[:-1]
    elif val.endswith("-"):
        return "-" + val[:-1]
    else:
        return val


df_2["LAT"] = df_2["LAT"].apply(move_sign)
df_2["LON"] = df_2["LON"].apply(move_sign)

print(df_2["LAT"].unique())

df_2["LAT"] = df_2["LAT"].astype(float)
print((df_2["LAT"] == df_2["Latitude"]).all())

print(df_2["Latitude"].unique())

mask_2 = df_2["LAT"] != df_2["Latitude"]
df_diff_2 = df_2.loc[mask_2, ["LAT", "Latitude"]]
print(df_diff_2.head(20))

df_2["LON"] = df_2["LON"].astype(float)

print(df_2.info(max_cols=None))

# merge the data 1 and data 2

df_merged = pd.merge(df, df_2, left_on="STA", right_on="WBAN", how="left")

print(df_merged.columns)
print(df_merged.info(max_cols=None))

df_merge_corr = sns.heatmap(df_merged.corr(numeric_only=True), annot=True)
plt.show()

# regression

df_merged["TempRange"] = df_merged["MaxTemp"] - df_merged["MinTemp"]
df_merged["Season"] = ((df_merged["MO"] % 12 + 3) // 3)

# collect

X = df_merged[
    ["MaxTemp", 'MeanTemp', "MinTemp", "Precip Final Mean", "PoorWeather", "YR", "MO", "DA", "Latitude", "Longitude",
     "ELEV",
     "TempRange", "Season"]]
y = df_merged["Snowfall"]

# split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=15)

# redundancy, multicollinearity, overfitting

print(X_train.corr().iloc[0, 2])


def correlation_for_dropping(df_merged, threshold):
    columns_to_drop = set()
    corr = df_merged.corr()
    for i in range(len(corr.columns)):
        for j in range(i):
            if abs(corr.iloc[i, j]) > threshold:
                columns_to_drop.add(corr.columns[i])
    return columns_to_drop


columns_dropping = correlation_for_dropping(X_train, 0.90)
print(columns_dropping)

X_train.drop(columns_dropping, axis=1, inplace=True)
X_test.drop(columns_dropping, axis=1, inplace=True)

print(X_train.columns)
print(X_train.shape)

# scale

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# train

regression = LinearRegression()
regression.fit(X_train_scaled, y_train)

# prediction

y_pred = regression.predict(X_test_scaled)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
score = r2_score(y_test, y_pred)
rmse = np.sqrt(mse)
adjusted_score = 1 - (1 - score) * (len(y_test) - 1) / (len(y_test) - X_test_scaled.shape[1] - 1)

print("mean absolute error: ", mae)
print("mean squared error: ", mse)
print("r2 score: ", score)
print("root mean squared error: ", rmse)
print("adjusted r2 score: ", adjusted_score)
plt.scatter(y_test, y_pred)
plt.show()


# PIPELINE

def poly_regression(degree):
    poly_features = PolynomialFeatures(degree=degree, include_bias=True)
    lin_reg = LinearRegression()
    scaler_for_pipe = StandardScaler()
    pipeline = Pipeline([
        ("scaler", scaler_for_pipe),
        ("poly_features", poly_features),
        ("lin_reg", lin_reg),
    ])

    pipeline.fit(X_train, y_train)
    score_new = pipeline.score(X_test, y_test)
    print(f" for {degree}. degree r2 score: {score_new}")


for degree in [1, 2, 3]:
    poly_regression(degree)

# polynomial

# polynomial features

poly = PolynomialFeatures(degree=2, include_bias=True)
X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)

# regression
regression_poly = LinearRegression()
regression_poly.fit(X_train_poly, y_train)

# prediction

y_pred_poly = regression_poly.predict(X_test_poly)

mae_poly = mean_absolute_error(y_test, y_pred_poly)
mse_poly = mean_squared_error(y_test, y_pred_poly)
score_poly = r2_score(y_test, y_pred_poly)
rmse_poly = np.sqrt(mse_poly)
adjusted_score_poly = 1 - (1 - score_poly) * (len(y_test) - 1) / (len(y_test) - X_test_poly.shape[1] - 1)

print("mean absolute error: ", mae_poly)
print("mean squared error: ", mse_poly)
print("r2 score: ", score_poly)
print("root mean squared error: ", rmse_poly)
print("adjusted r2 score: ", adjusted_score_poly)
plt.scatter(y_test, y_pred_poly)
plt.show()

# RİDGE

# regression

ridge = Ridge()
ridge.fit(X_train_scaled, y_train)

# prediction

y_pred_ridge = ridge.predict(X_test_scaled)

mae_ridge = mean_absolute_error(y_test, y_pred_ridge)
mse_ridge = mean_squared_error(y_test, y_pred_ridge)
score_ridge = r2_score(y_test, y_pred_ridge)
rmse_ridge = np.sqrt(mse_ridge)
adjusted_score_ridge = 1 - (1 - score_ridge) * (len(y_test) - 1) / (len(y_test) - X_test_scaled.shape[1] - 1)

print("mean absolute error: ", mae_ridge)
print("mean squared error: ", mse_ridge)
print("r2 score: ", score_ridge)
print("root mean squared error: ", rmse_ridge)
print("adjusted r2 score: ", adjusted_score_ridge)

# LASSO
# regression

lasso = Lasso()
lasso.fit(X_train_scaled, y_train)

# prediction

y_pred_lasso = lasso.predict(X_test_scaled)

mae_lasso = mean_absolute_error(y_test, y_pred_lasso)
mse_lasso = mean_squared_error(y_test, y_pred_lasso)
score_lasso = r2_score(y_test, y_pred_lasso)
rmse_lasso = np.sqrt(mse_lasso)
adjusted_score_lasso = 1 - (1 - score_lasso) * (len(y_test) - 1) / (len(y_test) - X_test_scaled.shape[1] - 1)

print("mean absolute error: ", mae_lasso)
print("mean squared error: ", mse_lasso)
print("r2 score: ", score_lasso)
print("root mean squared error: ", rmse_lasso)
print("adjusted r2 score: ", adjusted_score_lasso)

# ELASTİC NET

# regression

elastic = ElasticNet()
elastic.fit(X_train_scaled, y_train)

# prediction

y_pred_elastic = elastic.predict(X_test_scaled)

mae_elastic = mean_absolute_error(y_test, y_pred_elastic)
mse_elastic = mean_squared_error(y_test, y_pred_elastic)
score_elastic = r2_score(y_test, y_pred_elastic)
rmse_elastic = np.sqrt(mse_elastic)
adjusted_score_elastic = 1 - (1 - score_elastic) * (len(y_test) - 1) / (len(y_test) - X_test_scaled.shape[1] - 1)

print("mean absolute error: ", mae_elastic)
print("mean squared error: ", mse_elastic)
print("r2 score: ", score_elastic)
print("root mean squared error: ", rmse_elastic)
print("adjusted r2 score: ", adjusted_score_elastic)

# RİDGECV

# regression

ridge_cv = RidgeCV(cv=5)
ridge_cv.fit(X_train_scaled, y_train)

# prediction

y_pred_ridge_cv = ridge_cv.predict(X_test_scaled)

mae_ridge_cv = mean_absolute_error(y_test, y_pred_ridge_cv)
mse_ridge_cv = mean_squared_error(y_test, y_pred_ridge_cv)
score_ridge_cv = r2_score(y_test, y_pred_ridge_cv)
rmse_ridge_cv = np.sqrt(mse_ridge_cv)
adjusted_score_ridge_cv = 1 - (1 - score_ridge_cv) * (len(y_test) - 1) / (len(y_test) - X_test_scaled.shape[1] - 1)

print("mean absolute error: ", mae_ridge_cv)
print("mean squared error: ", mse_ridge_cv)
print("r2 score: ", score_ridge_cv)
print("root mean squared error: ", rmse_ridge_cv)
print("adjusted r2 score: ", adjusted_score_ridge_cv)

# LASSOCV

# regression

lasso_cv = LassoCV(cv=5)
lasso_cv.fit(X_train_scaled, y_train)

# prediction

y_pred_lasso_cv = lasso_cv.predict(X_test_scaled)

mae_lasso_cv = mean_absolute_error(y_test, y_pred_lasso_cv)
mse_lasso_cv = mean_squared_error(y_test, y_pred_lasso_cv)
score_lasso_cv = r2_score(y_test, y_pred_lasso_cv)
rmse_lasso_cv = np.sqrt(mse_lasso_cv)
adjusted_score_lasso_cv = 1 - (1 - score_lasso_cv) * (len(y_test) - 1) / (len(y_test) - X_test_scaled.shape[1] - 1)

print("mean absolute error: ", mae_lasso_cv)
print("mean squared error: ", mse_lasso_cv)
print("r2 score: ", score_lasso_cv)
print("root mean squared error: ", rmse_lasso_cv)
print("adjusted r2 score: ", adjusted_score_lasso_cv)

# ELASTİCNETCV

# regression

elastic_cv = ElasticNetCV(cv=5)
elastic_cv.fit(X_train_scaled, y_train)

# prediction

y_pred_elastic_cv = elastic_cv.predict(X_test_scaled)

mae_elastic_cv = mean_absolute_error(y_test, y_pred_elastic_cv)
mse_elastic_cv = mean_squared_error(y_test, y_pred_elastic_cv)
score_elastic_cv = r2_score(y_test, y_pred_elastic_cv)
rmse_elastic_cv = np.sqrt(mse_elastic_cv)
adjusted_score_elastic_cv = 1 - (1 - score_elastic_cv) * (len(y_test) - 1) / (len(y_test) - X_test_scaled.shape[1] - 1)

print("mean absolute error: ", mae_elastic_cv)
print("mean squared error: ", mse_elastic_cv)
print("r2 score: ", score_elastic_cv)
print("root mean squared error: ", rmse_elastic_cv)
print("adjusted r2 score: ", adjusted_score_elastic_cv)

# CHOOSE PERFECT MODEL

# little sample


df_sample = df_merged.sample(20000, random_state=15)

X_sample = df_sample[
    ["MaxTemp", 'MeanTemp', "MinTemp", "Precip Final Mean", "PoorWeather", "YR", "MO", "DA", "Latitude", "Longitude",
     "ELEV",
     "TempRange", "Season"]]
y_sample = df_sample["Snowfall"]

# split

X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_sample, y_sample, test_size=0.30, random_state=15)


# redundancy, multicollinearity, overfitting

def correlation_for_dropping_sample(df_sample, threshold_sample):
    columns_to_drop_sample = set()
    corr_sample = df_sample.corr()
    for i in range(len(corr_sample.columns)):
        for j in range(i):
            if abs(corr_sample.iloc[i, j]) > threshold_sample:
                columns_to_drop_sample.add(corr_sample.columns[i])
    return columns_to_drop_sample


columns_dropping_sample = correlation_for_dropping_sample(X_train_s, 0.90)
print(columns_dropping_sample)

X_train_s.drop(columns_dropping_sample, axis=1, inplace=True)
X_test_s.drop(columns_dropping_sample, axis=1, inplace=True)

print(X_train_s.columns)
print(X_train_s.shape)

# scale

scaler_s = StandardScaler()
X_train_s_scaled = scaler_s.fit_transform(X_train_s)
X_test_s_scaled = scaler_s.transform(X_test_s)

# train

regression_s = LinearRegression()
regression_s.fit(X_train_s_scaled, y_train_s)

# prediction

y_pred_s = regression_s.predict(X_test_s_scaled)

# metrics

mae_s = mean_absolute_error(y_test_s, y_pred_s)
mse_s = mean_squared_error(y_test_s, y_pred_s)
rmse_s = np.sqrt(mse_s)
score_s = r2_score(y_test_s, y_pred_s)
adjusted_score_s = 1 - (1 - score_s) * (len(y_test_s) - 1) / (len(y_test_s) - X_test_s_scaled.shape[1] - 1)

print("mean absolute error (sample): ", mae_s)
print("mean squared error (sample): ", mse_s)
print("root mean squared error (sample): ", rmse_s)
print("r2 score (sample): ", score_s)
print("adjusted r2 score (sample): ", adjusted_score_s)

# Lazy Predict

reg_perfect = LazyRegressor(verbose=0, ignore_warnings=True, custom_metric=None)
models, predictions = reg_perfect.fit(X_train_s, X_test_s, y_train_s, y_test_s)
print(models)

# overfitting test

model = RandomForestRegressor(random_state=15)
model.fit(X_train, y_train)

print("Train R²:", model.score(X_train, y_train))
print("Test R²:", model.score(X_test, y_test))

# BEST MODEL ExtraTreesRegressor we check the lazy predict

# ExtraTreesRegressor

# regression

extra_tree_reg = ExtraTreesRegressor()
extra_tree_reg.fit(X_train_scaled, y_train)

# Prediction

y_pred_extra_tree_reg = extra_tree_reg.predict(X_test_scaled)

mae_etr = mean_absolute_error(y_test, y_pred_extra_tree_reg)
mse_etr = mean_squared_error(y_test, y_pred_extra_tree_reg)
score_etr = r2_score(y_test, y_pred_extra_tree_reg)
rmse_etr = np.sqrt(mse_etr)
adjusted_score_etr = 1 - (1 - score_etr) * (len(y_test) - 1) / (len(y_test) - X_test_scaled.shape[1] - 1)

print("mean absolute error: ", mae_etr)
print("mean squared error: ", mse_etr)
print("r2 score: ", score_etr)
print("root mean squared error: ", rmse_etr)
print("adjusted r2 score: ", adjusted_score_etr)

# DATA VISUALIZATION

plt.subplot(3, 3, 1)
plt.title("LİNEAR REGRESSİON")
plt.scatter(x=y_test, y=y_pred)
plt.xlabel("test values")
plt.ylabel("prediction")
plt.text(0.5, -0.4, f"Model R² Score: {score}", transform=plt.gca().transAxes,
         fontsize=10, color="red", horizontalalignment="center", verticalalignment="center")

plt.subplot(3, 3, 2)
plt.title("2. DEGREE POLINOMIAL REGRESSION")
plt.scatter(x=y_test, y=y_pred_poly)
plt.xlabel("test values")
plt.ylabel("prediction")
plt.text(0.5, -0.4, f"Model R² Score: {score_poly}", transform=plt.gca().transAxes,
         fontsize=10, color="red", horizontalalignment="center", verticalalignment="center")

plt.subplot(3, 3, 3)
plt.title("RIDGE")
plt.scatter(x=y_test, y=y_pred_ridge)
plt.xlabel("test values")
plt.ylabel("prediction")
plt.text(0.5, -0.4, f"Model R² Score: {score_ridge}", transform=plt.gca().transAxes,
         fontsize=10, color="red", horizontalalignment="center", verticalalignment="center")

plt.subplot(3, 3, 4)
plt.title("LASSO")
plt.scatter(x=y_test, y=y_pred_lasso)
plt.xlabel("test values")
plt.ylabel("prediction")
plt.text(0.5, -0.4, f"Model R² Score: {score_lasso}", transform=plt.gca().transAxes,
         fontsize=10, color="red", horizontalalignment="center", verticalalignment="center")

plt.subplot(3, 3, 5)
plt.title("ELASTICNET")
plt.scatter(x=y_test, y=y_pred_elastic)
plt.xlabel("test values")
plt.ylabel("prediction")
plt.text(0.5, -0.4, f"Model R² Score: {score_elastic}", transform=plt.gca().transAxes,
         fontsize=10, color="red", horizontalalignment="center", verticalalignment="center")

plt.subplot(3, 3, 6)
plt.title("RIDGECV - cv=5")
plt.scatter(x=y_test, y=y_pred_ridge_cv)
plt.xlabel("test values")
plt.ylabel("prediction")
plt.text(0.5, -0.4, f"Model R² Score: {score_ridge_cv}", transform=plt.gca().transAxes,
         fontsize=10, color="red", horizontalalignment="center", verticalalignment="center")

plt.subplot(3, 3, 7)
plt.title("LASSOCV - cv=5")
plt.scatter(x=y_test, y=y_pred_lasso_cv)
plt.xlabel("test values")
plt.ylabel("prediction")
plt.text(0.5, -0.4, f"Model R² Score: {score_lasso_cv}", transform=plt.gca().transAxes,
         fontsize=10, color="red", horizontalalignment="center", verticalalignment="center")

plt.subplot(3, 3, 8)
plt.title("ELASTICNETCV - cv=5")
plt.scatter(x=y_test, y=y_pred_elastic_cv)
plt.xlabel("test values")
plt.ylabel("prediction")
plt.text(0.5, -0.4, f"Model R² Score: {score_elastic_cv}", transform=plt.gca().transAxes,
         fontsize=10, color="red", horizontalalignment="center", verticalalignment="center")

plt.subplot(3, 3, 9)
plt.title("EXTRA TREE REGRESSİON")
plt.scatter(x=y_test, y=y_pred_extra_tree_reg)
plt.xlabel("test values")
plt.ylabel("prediction")
plt.text(0.5, -0.4, f"Model R² Score: {score_etr}", transform=plt.gca().transAxes,
         fontsize=10, color="red", horizontalalignment="center", verticalalignment="center")

plt.tight_layout(pad=0.03)
plt.show()
