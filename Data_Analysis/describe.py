import sys

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

try:
    from .count import cloned_count
except ImportError:
    from count import cloned_count
try:
    from .mean import cloned_mean
except ImportError:
    from mean import cloned_mean
try:
    from .std import cloned_std
except ImportError:
    from std import cloned_std
try:
    from .variance import cloned_var
except ImportError:
    from Data_Analysis.variance import cloned_var
try:
    from .min import cloned_min
except ImportError:
    from min import cloned_min
try:
    from .max import cloned_max
except ImportError:
    from max import cloned_max
try:
    from .quantile import cloned_quantile
except ImportError:
    from quantile import cloned_quantile


def load_dataset(path: str) -> pd.DataFrame:
    """Load a CSV file into a DataFrame."""
    assert isinstance(path, str), "Path should be str"
    assert path.endswith("csv"), "Path should be .csv"
    return pd.read_csv(path)


def cloned_describe(df: pd.DataFrame) -> pd.DataFrame:
    """Summary statistics of the numeric columns, like DataFrame.describe()
    plus a variance row.

    Rows: count, mean, std, var, min, 25%, 50%, 75%, max.
    """
    keep = [c for c in df.columns
            if is_numeric_dtype(df[c]) and not is_bool_dtype(df[c])]
    if not keep:
        raise ValueError("Cannot describe a DataFrame without numeric columns")
    df = df[keep]

    quartiles = cloned_quantile(df, [0.25, 0.5, 0.75])
    result = pd.DataFrame({
        "count": cloned_count(df).astype(float),
        "mean": cloned_mean(df),
        "std": cloned_std(df),
        "var": cloned_var(df),
        "min": cloned_min(df),
        "25%": quartiles.loc[0.25],
        "50%": quartiles.loc[0.5],
        "75%": quartiles.loc[0.75],
        "max": cloned_max(df),
    }).T
    return result.astype(float)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "../DATA/dataset_train.csv"
    try:
        print(cloned_describe(load_dataset(path)))
    except FileNotFoundError:
        print("File Not Found")
