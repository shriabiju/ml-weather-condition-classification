# AI-ML Assignment 6 — Weather Condition Classification using SVM and Open-Meteo API

## Objective
A weather analytics company wants to classify whether the weather is Cool or Warm
based on meteorological observations. This project develops an SVM (RBF kernel)
classification model using live weather data obtained from the Open-Meteo API.

## API Documentation Link
https://open-meteo.com/

Example request used by this notebook:
```
https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&hourly=temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m&forecast_days=7
```
No API key is required. The notebook queries this endpoint for 10 cities across
different climates to build a dataset with enough size and temperature variety.

## Libraries Used
- requests
- pandas
- numpy
- matplotlib
- scikit-learn (SVC, StandardScaler, train_test_split, metrics)

## Methodology
1. **Data Collection & Understanding** — Fetched a 7-day hourly forecast (temperature,
   relative humidity, surface pressure, wind speed) from the Open-Meteo API for 10
   cities spanning a wide range of climates, converted the combined JSON responses
   into a single Pandas DataFrame, and identified the four numerical inputs as
   features.
2. **Data Preprocessing** — Checked for missing values, dropped non-feature columns
   (`time`, `city`), created the `Weather_Class` target (Warm if temperature ≥ 25°C,
   else Cool), encoded it as a binary label, split the data 80/20, and standardized
   all features with `StandardScaler`.
3. **Model Development** — Trained an `SVC` classifier with `kernel="rbf"` and
   predicted the weather class on the test set.
4. **Model Evaluation** — Evaluated predictions using Accuracy, Precision, Recall,
   and F1-Score, and visualized results with a confusion matrix.

## Results
See `Assignment-6.ipynb` for exact metric values from your run — results depend on
the live forecast data pulled at run time, which changes day to day. In general, the
model is expected to score very highly, since `Weather_Class` is derived directly from
a threshold on `temperature_2m`, which is itself one of the four model features.

## Conclusion
This project used live weather data from the Open-Meteo API to classify weather
conditions as Warm or Cool with a Support Vector Machine. Hourly temperature, relative
humidity, surface pressure, and wind speed readings were collected for ten cities with
diverse climates, combined into a single dataset, and used to train an SVM classifier
with an RBF kernel after standardizing all features. The model achieved strong
performance, since the target variable was directly derived from a temperature
threshold, meaning the classification task closely tracked one of the input features.
Feature scaling was essential for this algorithm: SVM finds the maximum-margin
boundary between classes by computing distances in feature space, and without
standardization, a feature like surface pressure (measured in hundreds of hPa) would
overwhelm a feature like wind speed (measured in single-digit m/s) purely due to scale,
distorting the decision boundary. One advantage of SVM is its ability to model
non-linear relationships between features and the target through the kernel trick,
making it effective even when classes are not linearly separable in the original
feature space. One limitation of SVM is that it does not scale well to very large
datasets, since training time grows significantly with the number of samples, and its
performance is highly sensitive to the choice of kernel and hyperparameters such as C
and gamma.
