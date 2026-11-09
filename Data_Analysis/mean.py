import numpy as np
import pandas as pd
from pandas.api.types import is_complex_dtype, is_numeric_dtype


def _check_args(axis, skipna, numeric_only) -> None:
    if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer)):
        raise TypeError("axis must be an int (0 or 1)")
    if axis not in (0, 1):
        raise ValueError(f"No axis named {axis}: axis must be 0 or 1")
    if not isinstance(skipna, (bool, np.bool_)):
        raise TypeError("skipna must be a bool")
    if not isinstance(numeric_only, (bool, np.bool_)):
        raise TypeError("numeric_only must be a bool")


def _mean_of_columns(values: np.ndarray, axis: int, skipna: bool) -> np.ndarray:
    """Mean of a 2D array along axis, without numpy warnings.

    All-NaN (or empty) slices give NaN. With skipna=False, any NaN gives NaN.
    """
    valid = ~np.isnan(values)
    if skipna:
        total = np.where(valid, values, 0).sum(axis=axis)
        count = valid.sum(axis=axis)
    else:
        total = values.sum(axis=axis)
        count = np.full(total.shape, values.shape[axis])
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / count  


def cloned_mean(
    data_frame: "pd.DataFrame | pd.Series",
    axis: int = 0,
    skipna: bool = True,
    numeric_only: bool = False,
):
    """Mean of a DataFrame (-> Series of floats) or a Series (-> float).

    Behaves like pandas' ``mean``:
    - axis=0 averages each column, axis=1 averages each row (DataFrame only).
    - skipna=True ignores None/NaN/pd.NA/NaT; skipna=False returns NaN if any
      value is missing.
    - numeric_only=True drops non-numeric columns; with False, a non-numeric
      column raises TypeError. Booleans count as numeric (True=1, False=0).
    - All-missing or empty input gives NaN. Labels, including duplicates, are
      preserved.
    """
    _check_args(axis, skipna, numeric_only)

    if isinstance(data_frame, pd.Series):
        if axis != 0:
            raise ValueError("A Series only supports axis=0")
        dtype = data_frame.dtype
        if not is_numeric_dtype(dtype):
            raise TypeError(f"Cannot compute mean of Series with dtype {dtype}")
        target = complex if is_complex_dtype(dtype) else float
        values = data_frame.to_numpy(dtype=target, na_value=np.nan)
        return _mean_of_columns(values.reshape(-1, 1), 0, skipna)[0].item()

    if not isinstance(data_frame, pd.DataFrame):
        raise TypeError("data_frame must be a pandas DataFrame or Series")

    keep = [i for i, dtype in enumerate(data_frame.dtypes)
            if is_numeric_dtype(dtype)
            or (dtype == object and data_frame.iloc[:, i].isna().all())]
    if len(keep) != data_frame.shape[1]:
        if not numeric_only:
            bad = [str(data_frame.columns[i]) for i in range(data_frame.shape[1])
                   if i not in keep]
            raise TypeError(f"Cannot compute mean of non-numeric column(s): {bad}")
        data_frame = data_frame.iloc[:, keep]

    use_complex = any(is_complex_dtype(d) for d in data_frame.dtypes)
    values = data_frame.to_numpy(dtype=complex if use_complex else float,
                                 na_value=np.nan)
    result = _mean_of_columns(values, axis, skipna)
    index = data_frame.columns if axis == 0 else data_frame.index
    return pd.Series(result, index=index, name=None)
