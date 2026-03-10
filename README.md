# Predictive Maintenance using Machine Learning

## Overview
This project predicts the Remaining Useful Life (RUL) of aircraft engines using multivariate sensor time-series data.

The goal is to estimate how many cycles an engine can run before failure using machine learning models.

## Dataset
NASA Turbofan Engine Degradation Simulation Dataset  
Subset used: FD001

Each engine contains:
- 3 operational settings
- 21 sensor measurements
- time-series degradation cycles

## Machine Learning Pipeline

Data Processing  
→ Feature Engineering  
→ Model Training  
→ Model Comparison  
→ Evaluation  
→ Visualization

## Models Used

- Linear Regression
- Random Forest
- Gradient Boosting

## Evaluation Metric

Mean Absolute Error (MAE)

## Results

| Model | MAE |
|------|------|
Linear Regression | XX cycles |
Random Forest | XX cycles |
Gradient Boosting | XX cycles |

## Visualizations

### Prediction vs Actual
Shows predicted Remaining Useful Life compared with actual values.

### Feature Importance
Identifies which sensors most influence failure prediction.

### Error Distribution
Displays the distribution of prediction errors.

## Technologies Used

- Python
- Scikit-learn
- Pandas
- Matplotlib
- Seaborn

## Future Improvements

- LSTM time-series models
- advanced feature engineering
- cross-validation
