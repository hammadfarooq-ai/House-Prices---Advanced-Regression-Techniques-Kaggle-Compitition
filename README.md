# House Prices - Advanced Regression Techniques

A comprehensive machine learning solution for predicting house prices using advanced regression techniques, feature engineering, and ensemble modeling. This project was developed for the Kaggle competition "House Prices - Advanced Regression Techniques".

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Results](#results)
- [File Descriptions](#file-descriptions)
- [Future Improvements](#future-improvements)

## 🎯 Overview

This project predicts the sale price of residential homes in Ames, Iowa using a combination of:
- **Data Preprocessing**: Handling missing values, outliers, and data cleaning
- **Feature Engineering**: Creating 21+ meaningful features from domain knowledge
- **Exploratory Data Analysis**: Visualizing distributions and relationships
- **Advanced Modeling**: Training multiple ensemble models (Random Forest, Gradient Boosting, XGBoost, LightGBM)
- **Ensemble Methods**: Weighted averaging of predictions for optimal performance

## ✨ Features

### Data Preprocessing
- Intelligent missing value imputation based on data description
- Handling of categorical variables with proper encoding
- Log transformation for skewed numerical features
- Outlier detection and handling

### Feature Engineering
- **Area Features**: Total square footage, basement ratios, porch areas
- **Age Features**: House age, remodel age, garage age
- **Quality Scores**: Combined quality and condition metrics
- **Binary Features**: HasPool, HasGarage, HasFireplace, etc.
- **Ratio Features**: Room per square foot, bedroom ratio, lot area per SF

### Modeling
- **Random Forest**: 500 trees with optimized hyperparameters
- **Gradient Boosting**: 500 estimators with regularization
- **XGBoost**: 1000 estimators with advanced tuning
- **LightGBM**: Fast gradient boosting with leaf-wise growth
- **Ensemble**: Weighted combination based on cross-validation performance

### Evaluation
- 5-fold cross-validation for robust performance estimation
- RMSE on log-transformed target (competition metric)
- Comprehensive EDA visualizations

## 🚀 Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Required Packages
- pandas >= 1.5.0
- numpy >= 1.23.0
- matplotlib >= 3.6.0
- seaborn >= 0.12.0
- scikit-learn >= 1.2.0
- xgboost >= 1.7.0
- lightgbm >= 3.3.0

## 📖 Usage

### 1. Prepare Your Data

Ensure your data files are in the `data/` directory:
- `train.csv` - Training data with SalePrice
- `test.csv` - Test data for predictions
- `data_description.txt` - Feature descriptions (optional but recommended)

### 2. Run the Main Script

```bash
python house_prices_prediction.py
```

This will:
1. Load and preprocess the data
2. Engineer new features
3. Train multiple models
4. Create ensemble predictions
5. Generate `submission.csv` for Kaggle

### 3. Verify Submission

```bash
python verify_submission.py
```

### 4. Submit to Kaggle

Upload `submission.csv` to the Kaggle competition.

## 📁 Project Structure

```
House Prices - Advanced Regression Techniques/
│
├── data/
│   ├── train.csv                 # Training dataset
│   ├── test.csv                  # Test dataset
│   ├── sample_submission.csv     # Sample submission format
│   └── data_description.txt      # Feature descriptions
│
├── house_prices_prediction.py    # Main prediction script
├── verify_submission.py          # Submission verification script
├── requirements.txt              # Python dependencies
├── README.md                     # This file
│
├── submission.csv                # Generated predictions (after running)
└── eda_visualizations.png        # EDA plots (after running)
```

## 🔬 Methodology

### 1. Data Preprocessing

- **Missing Values**: 
  - Numerical: Median imputation or 0 for area features
  - Categorical: Mode imputation or 'None'/'NA' based on data description
  - Special handling for GarageYrBlt (filled with YearBuilt)

### 2. Feature Engineering

Created 21+ new features including:
- `TotalSF`: Total square footage (basement + 1st + 2nd floor)
- `TotalBathrooms`: Combined bathroom count
- `HouseAge`: Years since construction
- `OverallScore`: Product of OverallQual and OverallCond
- `HasPool`, `HasGarage`, `HasFireplace`: Binary indicators
- And many more...

### 3. Encoding & Transformations

- **Label Encoding**: All categorical variables encoded numerically
- **Log Transformation**: Applied to 62 skewed numerical features
- **Target Transformation**: Log-transformed SalePrice for training

### 4. Modeling Strategy

- **Cross-Validation**: 5-fold K-Fold CV for model evaluation
- **Hyperparameter Tuning**: Optimized parameters for each model
- **Ensemble**: Weighted averaging based on CV RMSE scores

### 5. Model Details

| Model | Estimators | Learning Rate | Max Depth | CV RMSE |
|-------|-----------|---------------|-----------|---------|
| Random Forest | 500 | - | 15 | 0.1382 |
| Gradient Boosting | 500 | 0.05 | 5 | 0.1328 |
| XGBoost | 1000 | 0.01 | 5 | 0.1331 |
| LightGBM | 1000 | 0.01 | 5 | 0.1315 |

## 📊 Results

### Cross-Validation Performance

- **Best Single Model**: LightGBM (RMSE: 0.1315)
- **Ensemble RMSE**: Weighted combination of all models
- **Prediction Range**: $51,674 - $514,685
- **Mean Prediction**: $177,167

### Top Correlated Features

1. OverallQual (0.79)
2. TotalSF (0.76)
3. GrLivArea (0.70)
4. GarageCars (0.64)
5. TotalBathrooms (0.63)

### Ensemble Weights

- Random Forest: 24.21%
- Gradient Boosting: 25.20%
- XGBoost: 25.14%
- LightGBM: 25.44%

## 📄 File Descriptions

### `house_prices_prediction.py`
Main script containing:
- Data loading and preprocessing
- Feature engineering functions
- Model training and evaluation
- Ensemble prediction generation
- Submission file creation

### `verify_submission.py`
Utility script to verify:
- Submission file format
- Data integrity (no negatives, no nulls)
- Prediction statistics

### `requirements.txt`
Python package dependencies with version specifications.

### `submission.csv`
Final predictions in Kaggle submission format:
- Column 1: Id (house ID)
- Column 2: SalePrice (predicted price)

## 🔮 Future Improvements

### Potential Enhancements

1. **Hyperparameter Optimization**
   - GridSearchCV or RandomizedSearchCV
   - Bayesian optimization (Optuna)
   - Automated hyperparameter tuning

2. **Advanced Feature Engineering**
   - Polynomial features
   - Interaction terms
   - Neighborhood-based features
   - Time-based features (seasonal effects)

3. **Model Improvements**
   - Stacking with meta-learner
   - Neural networks (deep learning)
   - CatBoost addition
   - Model blending techniques

4. **Data Analysis**
   - Outlier detection and removal
   - Feature selection (importance-based)
   - Dimensionality reduction
   - Advanced EDA

5. **Validation Strategy**
   - Time-based splits
   - Stratified K-Fold
   - Custom validation schemes

## 📝 Notes

- The evaluation metric is **RMSE of log-transformed SalePrice**
- All models are trained on log-transformed target
- Predictions are transformed back to original scale using `expm1()`
- The solution handles Windows multiprocessing limitations

## 🤝 Contributing

Feel free to fork this project and submit improvements via pull requests!

## 📜 License

This project is for educational purposes and Kaggle competition participation.

## 🙏 Acknowledgments

- Kaggle for hosting the competition
- Ames Housing dataset contributors
- Open-source ML libraries (scikit-learn, XGBoost, LightGBM)

---

**Happy Predicting! 🏠💰**

