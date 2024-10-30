import pandas as pd
import numpy as np

COLUMNS = ['id', 'loan_status']


def validate(frame, ids):
    if list(frame) != COLUMNS or frame.isna().any().any():
        raise ValueError('Missing values or incorrect columns')
    keys = frame['id']
    if not keys.is_unique or keys.tolist() != ids.tolist():
        raise ValueError('Incorrect IDs or row order')
    values = frame['loan_status']
    values = pd.to_numeric(values, errors='raise')
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite predictions')
    if not values.between(0, 1).all():
        raise ValueError('Unexpected prediction')


if __name__ == '__main__':
    expected = pd.read_csv('data/test.csv', usecols=['id'], dtype=str)
    result = pd.read_csv('output/submission.csv', dtype=str)
    validate(result, expected['id'])
    print(len(result), 'rows verified')
