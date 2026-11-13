import sys

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from count import cloned_count
from mean import cloned_mean
from std import cloned_std
from variance import cloned_var
from min import cloned_min
from max import cloned_max
from quantile import cloned_quantile


def load_dataset(path: str) -> pd.DataFrame:
    """Load a CSV file into a DataFrame."""
    assert isinstance(path, str), "Path should be str"
    assert path.endswith("csv"), "Path should be .csv"
    return pd.read_csv(path)


def cloned_describe(df: pd.DataFrame) -> pd.DataFrame:
    """Summary statistics of the numeric columns, like DataFrame.describe()
    plus variance, range and IQR rows.

    Rows: count, mean, std, var, min, 25%, 50%, 75%, max, range, IQR.
    A Series gives a Series with those labels (like Series.describe()).
    """
    if isinstance(df, pd.Series):
        name = df.name if df.name is not None else 0
        return cloned_describe(df.to_frame(name))[name]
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
    })
    result["range"] = result["max"] - result["min"]
    result["IQR"] = result["75%"] - result["25%"]
    return result.T.astype(float)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "../DATA/dataset_train.csv"
    pd.options.display.float_format = "{:.6f}".format
    try:
        data = load_dataset(path)
        print(cloned_describe())
        # print(data.describe())
    except FileNotFoundError:
        print("File Not Found")
