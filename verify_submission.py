"""Quick verification of submission file"""
import pandas as pd

submission = pd.read_csv('submission.csv')
print(f"Submission shape: {submission.shape}")
print(f"Columns: {list(submission.columns)}")
print(f"Has negative values: {(submission['SalePrice'] < 0).any()}")
print(f"Has null values: {submission['SalePrice'].isnull().any()}")
print(f"Min price: ${submission['SalePrice'].min():,.2f}")
print(f"Max price: ${submission['SalePrice'].max():,.2f}")
print(f"Mean price: ${submission['SalePrice'].mean():,.2f}")
print("\nFirst 10 rows:")
print(submission.head(10))
print("\nLast 10 rows:")
print(submission.tail(10))

