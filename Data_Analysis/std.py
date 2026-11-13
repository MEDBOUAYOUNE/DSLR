import numpy as np
import pandas as pd
from pandas.api.types import is_complex_dtype, is_numeric_dtype

try:
    from .mean import _check_args
    from .variance import _var_of_columns
except ImportError:
    from mean import _check_args
    from Data_Analysis.variance import _var_of_columns


def _is_std_numeric(dtype) -> bool:
    return is_numeric_dtype(dtype) and not is_complex_dtype(dtype)


def _std_of_columns(values: np.ndarray, axis: int, skipna: bool,
                    ddof: int) -> np.ndarray:
    """Standard deviation of a 2D array along axis (square root of the variance)."""
    with np.errstate(invalid="ignore"):
        return np.sqrt(_var_of_columns(values, axis, skipna, ddof))


def cloned_std(
    data_frame: "pd.DataFrame | pd.Series",
    axis: int = 0,
    skipna: bool = True,
    numeric_only: bool = False,
    ddof: int = 1,
):
    """Standard deviation of a DataFrame (-> Series of floats) or a Series (-> float).

    Behaves like pandas' ``std``:
    - axis=0 computes each column, axis=1 each row (DataFrame only).
    - ddof is the delta degrees of freedom: the divisor is n - ddof
      (1 = sample std, 0 = population std).
    - skipna=True ignores None/NaN/pd.NA/NaT; skipna=False returns NaN if any
      value is missing.
    - numeric_only=True drops non-numeric columns; with False, a non-numeric
      column raises TypeError. Booleans count as numeric (True=1, False=0).
    - All-missing, empty, or n - ddof <= 0 gives NaN. Labels, including
      duplicates, are preserved.
    """
    _check_args(axis, skipna, numeric_only)
    if isinstance(ddof, (bool, np.bool_)) or not isinstance(ddof, (int, np.integer)):
        raise TypeError("ddof must be an int")

    if isinstance(data_frame, pd.Series):
        if axis != 0:
            raise ValueError("A Series only supports axis=0")
        dtype = data_frame.dtype
        if not _is_std_numeric(dtype):
            raise TypeError(f"Cannot compute std of Series with dtype {dtype}")
        values = data_frame.to_numpy(dtype=float, na_value=np.nan)
        return _std_of_columns(values.reshape(-1, 1), 0, skipna, ddof)[0].item()

    if not isinstance(data_frame, pd.DataFrame):
        raise TypeError("data_frame must be a pandas DataFrame or Series")

    keep = [i for i, dtype in enumerate(data_frame.dtypes)
            if _is_std_numeric(dtype)
            or (dtype == object and data_frame.iloc[:, i].isna().all())]
    if len(keep) != data_frame.shape[1]:
        if not numeric_only:
            bad = [str(data_frame.columns[i]) for i in range(data_frame.shape[1])
                   if i not in keep]
            raise TypeError(f"Cannot compute std of non-numeric column(s): {bad}")
        data_frame = data_frame.iloc[:, keep]

    values = data_frame.to_numpy(dtype=float, na_value=np.nan)
    result = _std_of_columns(values, axis, skipna, ddof)
    index = data_frame.columns if axis == 0 else data_frame.index
    return pd.Series(result, index=index, name=None)
