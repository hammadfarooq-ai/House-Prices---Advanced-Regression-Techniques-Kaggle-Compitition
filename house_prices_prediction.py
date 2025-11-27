"""
House Prices - Advanced Regression Techniques
Comprehensive solution with preprocessing, EDA, feature engineering, and ensemble modeling
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import KFold, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.metrics import mean_squared_error
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    try:
        plt.style.use('seaborn-darkgrid')
    except:
        plt.style.use('ggplot')
sns.set_palette("husl")

# Load data
print("Loading data...")
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
sample_submission = pd.read_csv('data/sample_submission.csv')

print(f"Train shape: {train.shape}")
print(f"Test shape: {test.shape}")

# Save Id columns
train_id = train['Id']
test_id = test['Id']

# Remove Id columns
train.drop('Id', axis=1, inplace=True)
test.drop('Id', axis=1, inplace=True)

# Separate target variable
y_train = train['SalePrice']
train.drop('SalePrice', axis=1, inplace=True)

# Combine train and test for consistent preprocessing
all_data = pd.concat([train, test], ignore_index=True)
print(f"Combined data shape: {all_data.shape}")

# ============================================================================
# DATA PREPROCESSING
# ============================================================================

print("\n" + "="*80)
print("STEP 1: DATA PREPROCESSING")
print("="*80)

# Function to handle missing values
def handle_missing_values(df):
    """Handle missing values based on data description"""
    df = df.copy()
    
    # Fill missing values for numerical columns
    # LotFrontage: Linear feet of street connected to property
    df['LotFrontage'] = df['LotFrontage'].fillna(df['LotFrontage'].median())
    
    # MasVnrArea: Masonry veneer area
    df['MasVnrArea'] = df['MasVnrArea'].fillna(0)
    
    # GarageYrBlt: Year garage was built (fill with YearBuilt if missing)
    df['GarageYrBlt'] = df['GarageYrBlt'].fillna(df['YearBuilt'])
    
    # Fill missing values for categorical columns that should be 'None' or 'NA'
    categorical_none = ['Alley', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 
                       'BsmtFinType2', 'FireplaceQu', 'GarageType', 'GarageFinish', 
                       'GarageQual', 'GarageCond', 'PoolQC', 'Fence', 'MiscFeature']
    
    for col in categorical_none:
        if col in df.columns:
            df[col] = df[col].fillna('None')
    
    # Fill other categorical columns with mode
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])
    
    # Fill remaining numerical columns with 0
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(0)
    
    return df

all_data = handle_missing_values(all_data)
print("Missing values handled.")

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

print("\n" + "="*80)
print("STEP 2: FEATURE ENGINEERING")
print("="*80)

def create_features(df):
    """Create new features based on domain knowledge"""
    df = df.copy()
    
    # Total square footage
    df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']
    df['TotalBathrooms'] = df['FullBath'] + 0.5 * df['HalfBath'] + df['BsmtFullBath'] + 0.5 * df['BsmtHalfBath']
    df['TotalPorchSF'] = df['OpenPorchSF'] + df['EnclosedPorch'] + df['3SsnPorch'] + df['ScreenPorch']
    
    # Age features
    df['HouseAge'] = df['YrSold'] - df['YearBuilt']
    df['RemodAge'] = df['YrSold'] - df['YearRemodAdd']
    df['GarageAge'] = df['YrSold'] - df['GarageYrBlt']
    df['GarageAge'] = df['GarageAge'].fillna(0)
    
    # Quality and condition scores
    df['OverallScore'] = df['OverallQual'] * df['OverallCond']
    
    # ExterQual and ExterCond mapping (handle if already encoded)
    if df['ExterQual'].dtype == 'object':
        exter_qual_map = {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1, 'None': 0}
        exter_cond_map = {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1, 'None': 0}
        df['ExterQualNum'] = df['ExterQual'].map(exter_qual_map).fillna(3)
        df['ExterCondNum'] = df['ExterCond'].map(exter_cond_map).fillna(3)
    else:
        # Already encoded, normalize to 0-5 scale if needed
        df['ExterQualNum'] = df['ExterQual']
        df['ExterCondNum'] = df['ExterCond']
    
    df['ExterScore'] = df['ExterQualNum'] * df['ExterCondNum']
    df.drop(['ExterQualNum', 'ExterCondNum'], axis=1, inplace=True, errors='ignore')
    
    # Basement features
    df['BsmtFinSF'] = df['BsmtFinSF1'] + df['BsmtFinSF2']
    df['BsmtUnfRatio'] = df['BsmtUnfSF'] / (df['TotalBsmtSF'] + 1)
    
    # Garage features
    df['GarageCarsPerArea'] = df['GarageCars'] / (df['GarageArea'] + 1)
    
    # Lot features
    df['LotAreaPerSF'] = df['LotArea'] / (df['TotalSF'] + 1)
    
    # LotShape mapping (handle if already encoded)
    if df['LotShape'].dtype == 'object':
        df['LotShapeScore'] = df['LotShape'].map({'Reg': 4, 'IR1': 3, 'IR2': 2, 'IR3': 1}).fillna(3)
    else:
        df['LotShapeScore'] = df['LotShape']
    
    # Room features
    df['RoomPerSF'] = df['TotRmsAbvGrd'] / (df['GrLivArea'] + 1)
    df['BedroomRatio'] = df['BedroomAbvGr'] / (df['TotRmsAbvGrd'] + 1)
    
    # Has features (binary)
    df['HasPool'] = (df['PoolArea'] > 0).astype(int)
    df['Has2ndFloor'] = (df['2ndFlrSF'] > 0).astype(int)
    df['HasGarage'] = (df['GarageArea'] > 0).astype(int)
    df['HasBsmt'] = (df['TotalBsmtSF'] > 0).astype(int)
    df['HasFireplace'] = (df['Fireplaces'] > 0).astype(int)
    df['HasPorch'] = (df['TotalPorchSF'] > 0).astype(int)
    
    # MSSubClass as categorical
    df['MSSubClass'] = df['MSSubClass'].astype(str)
    
    # MoSold and YrSold as categorical (seasonal effects)
    df['MoSold'] = df['MoSold'].astype(str)
    df['YrSold'] = df['YrSold'].astype(str)
    
    return df

all_data = create_features(all_data)
print("Features created.")

# ============================================================================
# ENCODING AND TRANSFORMATIONS
# ============================================================================

print("\n" + "="*80)
print("STEP 3: ENCODING AND TRANSFORMATIONS")
print("="*80)

# Label encode categorical variables
label_encoders = {}
categorical_cols = all_data.select_dtypes(include=['object']).columns

for col in categorical_cols:
    le = LabelEncoder()
    all_data[col] = le.fit_transform(all_data[col].astype(str))
    label_encoders[col] = le

print(f"Label encoded {len(categorical_cols)} categorical columns.")

# Handle skewed numerical features (log transform)
numerical_cols = all_data.select_dtypes(include=[np.number]).columns
skewed_cols = all_data[numerical_cols].apply(lambda x: x.skew()).sort_values(ascending=False)
skewed_cols = skewed_cols[abs(skewed_cols) > 0.75]

print(f"\nApplying log transformation to {len(skewed_cols)} skewed features...")
for col in skewed_cols.index:
    if col != 'SalePrice' and all_data[col].min() >= 0:  # Only transform non-negative values
        all_data[col] = np.log1p(all_data[col])

# Split back to train and test
X_train = all_data[:len(train)]
X_test = all_data[len(train):]

# Log transform target variable (for RMSE of log-transformed SalePrice)
y_train_log = np.log1p(y_train)

print(f"Train features shape: {X_train.shape}")
print(f"Test features shape: {X_test.shape}")

# ============================================================================
# EXPLORATORY DATA ANALYSIS
# ============================================================================

print("\n" + "="*80)
print("STEP 4: EXPLORATORY DATA ANALYSIS")
print("="*80)

# Create EDA visualizations
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Distribution of SalePrice
axes[0, 0].hist(y_train, bins=50, edgecolor='black')
axes[0, 0].set_title('Distribution of SalePrice', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('SalePrice')
axes[0, 0].set_ylabel('Frequency')

# Log-transformed SalePrice
axes[0, 1].hist(y_train_log, bins=50, edgecolor='black', color='green')
axes[0, 1].set_title('Distribution of Log-Transformed SalePrice', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Log(SalePrice)')
axes[0, 1].set_ylabel('Frequency')

# Correlation with target
train_with_target = X_train.copy()
train_with_target['SalePrice'] = y_train
correlations = train_with_target.corr()['SalePrice'].sort_values(ascending=False)
top_corr = correlations.head(10).drop('SalePrice')

axes[1, 0].barh(range(len(top_corr)), top_corr.values)
axes[1, 0].set_yticks(range(len(top_corr)))
axes[1, 0].set_yticklabels(top_corr.index)
axes[1, 0].set_title('Top 10 Features Correlated with SalePrice', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Correlation')

# OverallQual vs SalePrice
qual_price = train_with_target.groupby('OverallQual')['SalePrice'].mean()
axes[1, 1].plot(qual_price.index, qual_price.values, marker='o', linewidth=2, markersize=8)
axes[1, 1].set_title('OverallQual vs Average SalePrice', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('OverallQual')
axes[1, 1].set_ylabel('Average SalePrice')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('eda_visualizations.png', dpi=300, bbox_inches='tight')
print("EDA visualizations saved to 'eda_visualizations.png'")

# Print top correlations
print("\nTop 10 features correlated with SalePrice:")
print(correlations.head(11))

# ============================================================================
# MODELING
# ============================================================================

print("\n" + "="*80)
print("STEP 5: MODELING")
print("="*80)

# Prepare data for modeling
X_train_final = X_train.values
X_test_final = X_test.values
y_train_final = y_train_log.values

# K-Fold cross-validation
n_folds = 5
kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

# Store predictions for ensemble
test_predictions = {}
train_predictions = {}

# ============================================================================
# 1. Random Forest
# ============================================================================

print("\nTraining Random Forest...")
rf_model = RandomForestRegressor(
    n_estimators=500,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)

rf_scores = cross_val_score(rf_model, X_train_final, y_train_final, 
                            cv=kf, scoring='neg_mean_squared_error', n_jobs=1)
rf_rmse = np.sqrt(-rf_scores)
print(f"Random Forest CV RMSE: {rf_rmse.mean():.4f} (+/- {rf_rmse.std():.4f})")

rf_model.fit(X_train_final, y_train_final)
test_predictions['rf'] = rf_model.predict(X_test_final)

# ============================================================================
# 2. Gradient Boosting
# ============================================================================

print("\nTraining Gradient Boosting...")
gb_model = GradientBoostingRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=5,
    min_samples_split=5,
    min_samples_leaf=2,
    subsample=0.8,
    random_state=42
)

gb_scores = cross_val_score(gb_model, X_train_final, y_train_final, 
                           cv=kf, scoring='neg_mean_squared_error', n_jobs=1)
gb_rmse = np.sqrt(-gb_scores)
print(f"Gradient Boosting CV RMSE: {gb_rmse.mean():.4f} (+/- {gb_rmse.std():.4f})")

gb_model.fit(X_train_final, y_train_final)
test_predictions['gb'] = gb_model.predict(X_test_final)

# ============================================================================
# 3. XGBoost
# ============================================================================

print("\nTraining XGBoost...")
xgb_model = xgb.XGBRegressor(
    n_estimators=1000,
    learning_rate=0.01,
    max_depth=5,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=1,
    random_state=42,
    n_jobs=-1
)

xgb_scores = cross_val_score(xgb_model, X_train_final, y_train_final, 
                            cv=kf, scoring='neg_mean_squared_error', n_jobs=1)
xgb_rmse = np.sqrt(-xgb_scores)
print(f"XGBoost CV RMSE: {xgb_rmse.mean():.4f} (+/- {xgb_rmse.std():.4f})")

xgb_model.fit(X_train_final, y_train_final)
test_predictions['xgb'] = xgb_model.predict(X_test_final)

# ============================================================================
# 4. LightGBM
# ============================================================================

print("\nTraining LightGBM...")
lgb_model = lgb.LGBMRegressor(
    n_estimators=1000,
    learning_rate=0.01,
    max_depth=5,
    num_leaves=31,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

lgb_scores = cross_val_score(lgb_model, X_train_final, y_train_final, 
                            cv=kf, scoring='neg_mean_squared_error', n_jobs=1)
lgb_rmse = np.sqrt(-lgb_scores)
print(f"LightGBM CV RMSE: {lgb_rmse.mean():.4f} (+/- {lgb_rmse.std():.4f})")

lgb_model.fit(X_train_final, y_train_final)
test_predictions['lgb'] = lgb_model.predict(X_test_final)

# ============================================================================
# ENSEMBLE
# ============================================================================

print("\n" + "="*80)
print("STEP 6: ENSEMBLE PREDICTIONS")
print("="*80)

# Weighted ensemble based on CV performance
# Lower RMSE gets higher weight
rmse_scores = {
    'rf': rf_rmse.mean(),
    'gb': gb_rmse.mean(),
    'xgb': xgb_rmse.mean(),
    'lgb': lgb_rmse.mean()
}

# Inverse RMSE as weights (lower RMSE = higher weight)
weights = {k: 1/v for k, v in rmse_scores.items()}
total_weight = sum(weights.values())
weights = {k: v/total_weight for k, v in weights.items()}

print("\nEnsemble weights:")
for model, weight in weights.items():
    print(f"  {model.upper()}: {weight:.4f} (RMSE: {rmse_scores[model]:.4f})")

# Create ensemble prediction
ensemble_pred = np.zeros(len(X_test_final))
for model_name, pred in test_predictions.items():
    ensemble_pred += weights[model_name] * pred

# Transform back from log space
final_predictions = np.expm1(ensemble_pred)

# Ensure no negative predictions
final_predictions = np.maximum(final_predictions, 0)

# ============================================================================
# CREATE SUBMISSION
# ============================================================================

print("\n" + "="*80)
print("STEP 7: CREATING SUBMISSION FILE")
print("="*80)

submission = pd.DataFrame({
    'Id': test_id,
    'SalePrice': final_predictions
})

submission.to_csv('submission.csv', index=False)
print("Submission file saved to 'submission.csv'")
print(f"\nSubmission shape: {submission.shape}")
print(f"Prediction range: ${submission['SalePrice'].min():,.2f} - ${submission['SalePrice'].max():,.2f}")
print(f"Mean prediction: ${submission['SalePrice'].mean():,.2f}")

# Display first few predictions
print("\nFirst 10 predictions:")
print(submission.head(10))

print("\n" + "="*80)
print("COMPLETE! Submission file ready for Kaggle.")
print("="*80)

