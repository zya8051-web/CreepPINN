"""
Data loading for CreepPINN.

- load_layout(hole): sampling layout only (depth, date, t_days). Shipped in data/layouts/.
  Used as the template for synthetic fields, so S1-S5 and the small-B experiments are fully
  reproducible without the field readings.
- load_hole(hole): field readings (depth, date, disp). Not distributed; available from the
  corresponding author on reasonable request. Place them as data/field/<hole>.csv.
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / 'data'


def _add_days(df: pd.DataFrame) -> pd.DataFrame:
    df['date'] = pd.to_datetime(df['date'])
    df['t_days'] = (df['date'] - df['date'].min()).dt.total_seconds() / 86400
    return df.reset_index(drop=True)


def load_layout(hole: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / 'layouts' / f'{hole}_layout.csv')
    return _add_days(df[['depth', 'date']])


def load_hole(hole: str) -> pd.DataFrame:
    path = DATA / 'field' / f'{hole}.csv'
    if not path.exists():
        raise FileNotFoundError(
            f'{path} not found. Field readings are available from the corresponding author on '
            'reasonable request; see README. Synthetic experiments only need data/layouts/.')
    df = pd.read_csv(path)
    df = df.dropna(subset=['disp'])
    return _add_days(df[['depth', 'date', 'disp']])
