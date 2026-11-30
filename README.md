# Bangalore House Price Predictor

A machine learning project that predicts residential property prices in Bangalore, India, using property characteristics such as location, property type, area, configuration, amenities, building age, and proximity to metro stations.

The project covers the end-to-end machine learning workflow, from data cleaning and feature engineering to model training, evaluation, serialization, and API development.

## Project Objectives

- Analyze and clean a real-estate dataset.
- Perform exploratory data analysis (EDA).
- Engineer meaningful features for price prediction.
- Train and compare multiple regression models.
- Evaluate model performance using appropriate regression metrics.
- Develop a prediction API using FastAPI.
- Make house price predictions using property details.

## Dataset

**File:** `bangalore_housing_dirty.csv`

The dataset contains 5,000 records with information about residential properties in Bangalore.

Important features include:

- Locality and zone
- Property type
- Configuration (BHK)
- Total area and carpet area
- Bathrooms and balconies
- Floor information
- Furnishing status
- Building age
- Facing direction
- Availability status
- Distance to nearest metro station
- Maintenance charges
- Amenities
- Property price

**Target variable:** `price_lakhs`

Property prices are expressed in lakhs of Indian rupees.

> **Dataset limitation:** The dataset is synthetic. Model performance demonstrates how the machine learning workflow performs on this generated dataset and should not be interpreted as verified real-world Bangalore property price accuracy.

## Machine Learning Workflow

### 1. Data Cleaning

- Removed the property ID from the modelling features.
- Removed duplicate records.
- Handled missing values.
- Cleaned inconsistent area measurements.
- Corrected maintenance charge values.
- Handled invalid building age values.
- Identified structural missing values for plots.

### 2. Feature Engineering

Created additional features, including:

- `total_sqft_clean`
- `carpet_ratio`
- `amenity_count`
- `floor_no`
- `total_floors`
- `floor_ratio`
- `bhk`
- `is_studio`
- `is_rk`
- `has_study`
- `is_ready`
- `is_immediate`
- `is_uc_undated`

Additional transformations included logarithmic transformations of selected numerical features.

### 3. Data Preprocessing

Used Scikit-learn preprocessing pipelines.

- Median imputation for numerical features.
- Standard scaling for continuous numerical features.
- Missing-value indicators.
- Constant-value imputation for categorical features.
- One-hot encoding for categorical variables.
- Passthrough for binary features.

### 4. Model Training

The following regression algorithms were evaluated:

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

Hyperparameter tuning and cross-validation were performed to improve model performance.

### 5. Model Evaluation

The models were evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)
- Five-fold cross-validation

## Model Performance

The best-performing model was XGBoost trained using a logarithmically transformed target variable.

| Metric | Test Result |
|---|---:|
| MAE | 29.62 lakhs |
| RMSE | 52.49 lakhs |
| R² | 0.9395 |

Five-fold cross-validation results:

| Metric | Result |
|---|---:|
| Mean Validation MAE | 29.70 lakhs |
| Mean Validation RMSE | 52.00 lakhs |
| Mean Validation R² | 0.9421 |
| Validation R² Standard Deviation | 0.0030 |

The model predictions are transformed back to the original price scale using the inverse logarithmic transformation.

**Note:** These are results on a synthetic dataset and do not establish real-world predictive accuracy.

## Project Structure

```text
HousePricePredictorModel/
│
├── app/
│   ├── __init__.py
│   └── main.py
│
├── data/
│   └── bangalore_housing_dirty.csv
│
├── models/
│   └── bangalore_house_price_model.pkl
│
├── notebooks/
│   └── house_price_model.ipynb
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Technologies Used

- **Python** – Programming language
- **Pandas** – Data manipulation
- **NumPy** – Numerical computing
- **Matplotlib / Seaborn** – Data visualization
- **Scikit-learn** – Preprocessing, model evaluation and machine learning
- **XGBoost** – Gradient boosting regression
- **Joblib** – Model serialization
- **Google Colab** – Model development and API development
- **FastAPI** – API development
- **VS Code** – Project organization and development

## Model Deployment

The trained preprocessing and XGBoost model pipeline is saved using Joblib.

```text
models/bangalore_house_price_model.pkl
```

The planned FastAPI application will:

1. Accept property details as input.
2. Validate incoming data.
3. Pass the input through the saved preprocessing and prediction pipeline.
4. Return the predicted property price in lakhs.

API development and testing are being carried out in Google Colab.

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd HousePricePredictorModel
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Future Improvements

- Complete FastAPI implementation.
- Add input validation and error handling.
- Test API endpoints using Swagger UI.
- Build a simple frontend for price prediction.
- Explore additional regression models.
- Improve performance using more representative real-world property data.
- Deploy the API to a cloud platform.

## Author

Developed as an end-to-end machine learning project focused on residential property price prediction in Bangalore, India.