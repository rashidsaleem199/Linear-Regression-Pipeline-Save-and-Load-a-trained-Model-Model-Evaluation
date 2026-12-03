Linear Regression Pipeline: Train, Evaluate, Save and Load

A student project that goes one step beyond training a model: building a Linear Regression pipeline, evaluating it, saving it and loading it again for reuse.

Objectives
Build a Linear Regression pipeline
Train and evaluate the model
Save the trained model to a file
Load the saved model and make predictions without retraining
Workflow

Load data → Train/test split → Preprocess → Train → Evaluate → Save → Load → Predict

Requirements
bash
pip install numpy scikit-learn joblib
Example

This is a minimal, self-contained example of the workflow using synthetic data.

python
import joblib
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Data
X, y = make_regression(n_samples=200, n_features=3, noise=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression()),
])
pipeline.fit(X_train, y_train)

# Evaluate
predictions = pipeline.predict(X_test)
print("MAE:", mean_absolute_error(y_test, predictions))
print("MSE:", mean_squared_error(y_test, predictions))
print("R2 :", r2_score(y_test, predictions))

# Save and load
joblib.dump(pipeline, "linear_regression_pipeline.joblib")
loaded = joblib.load("linear_regression_pipeline.joblib")
print(loaded.predict(X_test[:5]))

Only load .joblib files from sources you trust.

Evaluation Metrics
Metric	Meaning	Better when
MAE	Average absolute error	Lower
MSE	Average squared error	Lower
R²	Share of variance explained by the model	Closer to 1
What This Project Covers
Why pipelines keep preprocessing and modelling together
How to judge a regression model
How to reuse a trained model
Author

Rashid Saleem, a student interested in coding and Machine Learning. GitHub: rashidsaleem199

Feedback and suggestions are welcome.
