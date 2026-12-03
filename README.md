# Bangalore House Price Prediction

A Machine Learning project that predicts residential property prices in Bangalore using property characteristics, location information, amenities, and other relevant features.

## Project Overview

The objective of this project is to develop a machine learning model capable of predicting Bangalore residential property prices based on various property attributes.

The project follows an end-to-end machine learning workflow, including data exploration, data cleaning, feature engineering, model development, hyperparameter tuning, model evaluation, and model serialization.

The final model uses **XGBoost with a log-transformed target variable** to improve prediction performance.

## Dataset

- **Dataset:** `bangalore_housing_dirty.csv`
- **Number of records:** 5,000
- **Target variable:** `price_lakhs`
- **Geographical focus:** Bangalore, India

The dataset contains property-related information such as:

- Locality and zone
- Property type and configuration
- Total area and carpet area
- Number of bathrooms and balconies
- Floor information
- Furnishing status
- Property age
- Availability
- Distance to the nearest metro
- Monthly maintenance
- Amenities

**Dataset note:** This project uses a synthetic dataset created for machine learning practice. Consequently, the model's performance should not be interpreted as evidence of real-world Bangalore property-price prediction accuracy.

## Project Workflow

### 1. Data Exploration and Cleaning
- Inspected dataset structure and data types.
- Identified missing values and inconsistent entries.
- Examined duplicates and anomalous values.
- Cleaned and standardized property attributes.
- Removed irrelevant identifiers.

### 2. Feature Engineering

Created additional features to improve the model's ability to learn property-price relationships.

Examples include:
- BHK extraction from property configuration.
- Area conversion into square feet.
- Maintenance cost per square foot.
- Amenity indicators and amenity count.
- Floor number and floor ratio.
- Property availability indicators.
- Balcony-related indicators.
- Carpet area ratio.
- Building age cleaning.

### 3. Data Preprocessing
- Handled missing numerical values using median imputation.
- Handled missing categorical values using constant imputation.
- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.
- Preserved binary features.
- Used a ColumnTransformer and Scikit-learn Pipeline.

### 4. Model Development

The following models were developed and evaluated:

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

Hyperparameter tuning was performed on the XGBoost model to improve predictive performance.

### 5. Model Evaluation

The final model was trained using a logarithmic transformation of the target variable (`log1p`), with predictions converted back to the original price scale using `expm1`.

## Model Performance

### Model Comparison

| Model | Test MAE (₹ Lakhs) | Test RMSE (₹ Lakhs) | Test R² |
|---|---:|---:|---:|
| Linear Regression | 45.34 | 73.48 | 0.8814 |
| Random Forest | 40.91 | 70.89 | 0.8896 |
| XGBoost Baseline | 31.55 | 58.65 | 0.9244 |
| Tuned XGBoost | 31.11 | 58.68 | 0.9243 |
| **XGBoost (Log Target)** | **29.62** | **52.49** | **0.9395** |

### 5-Fold Cross-Validation

The final XGBoost log-target model achieved the following cross-validation results:

| Metric | Result |
|---|---:|
| Mean Training MAE | 15.33 |
| Mean Validation MAE | 29.70 |
| Mean Training RMSE | 26.13 |
| Mean Validation RMSE | 52.00 |
| Mean Validation R² | 0.9421 |
| Validation R² Standard Deviation | 0.0030 |

The final model achieved a mean validation R² of **0.9421**, with a standard deviation of **0.0030** across five folds.

## Final Model

The selected model is an XGBoost Regressor trained on the logarithmically transformed target variable.

The complete preprocessing and prediction pipeline was serialized using Joblib.

**Saved model:**

`models/bangalore_house_price_model.pkl`

The serialized pipeline includes:
- Numerical preprocessing
- Categorical preprocessing
- Binary feature handling
- Trained XGBoost Regressor

Feature engineering is performed before passing data into the pipeline.

## Project Structure

```text
HousePricePredictorModel/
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

- Python
- Google Colab
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Jupyter Notebook

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/HousePricePredictorModel.git
```

Navigate to the project directory:

```bash
cd HousePricePredictorModel
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Open the Jupyter Notebook:

```bash
jupyter notebook
```

Navigate to:

`notebooks/house_price_model.ipynb`

The notebook contains the complete workflow, from initial data exploration to final model evaluation and serialization.

## Key Learnings

Through this project, I gained practical experience in:

- Data cleaning and preprocessing.
- Exploratory Data Analysis.
- Feature engineering.
- Handling missing and anomalous values.
- Building Scikit-learn preprocessing pipelines.
- Comparing regression algorithms.
- Hyperparameter tuning.
- Logarithmic target transformation.
- Cross-validation and model evaluation.
- Model serialization using Joblib.

## Future Improvements

- Train and validate the model using real-world Bangalore property data.
- Explore additional location-based features.
- Investigate model explainability using SHAP.
- Improve generalization through additional data and feature selection.
- Experiment with other gradient boosting algorithms.

## Disclaimer

This project is developed for educational and portfolio purposes. The dataset is synthetic, and the predictions are not intended for actual property valuation, investment decisions, or real estate transactions.

---

**Author:** YOUR NAME

**Project:** Bangalore House Price Prediction