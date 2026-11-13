import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype

try:
    from .mean import _check_args
except ImportError:
    from mean import _check_args


def _is_max_numeric(dtype) -> bool:
    return (is_numeric_dtype(dtype) or is_bool_dtype(dtype)) and not is_complex_dtype(dtype)


def _max_of_values(values, skipna: bool):
    """Largest of a 1D sequence of scalars (numbers, strings, dates, ...).

    None/NaN/pd.NA/NaT are missing. All-missing or empty gives NaN; with
    skipna=False, any missing value gives NaN. Values that cannot be compared
    with each other (e.g. a string and a number) raise TypeError.
    """
    present = [v for v in values if not pd.isna(v)]
    if not present or (not skipna and len(present) != len(values)):
        return np.nan
    return max(present)


def cloned_max(
    data_frame: "pd.DataFrame | pd.Series",
    axis: int = 0,
    skipna: bool = True,
    numeric_only: bool = False,
):
    """Maximum of a DataFrame (-> Series) or a Series (-> scalar).

    Behaves like pandas' ``max``:
    - axis=0 takes each column's maximum, axis=1 each row's (DataFrame only).
    - Works on numbers, booleans, strings (alphabetical order) and dates; values
      that cannot be compared with each other raise TypeError.
    - skipna=True ignores None/NaN/pd.NA/NaT; skipna=False returns NaN if any
      value is missing.
    - numeric_only=True keeps only numeric and boolean columns.
    - All-missing or empty input gives NaN. Labels, including duplicates, are
      preserved. The result dtype is inferred, so mixed columns give object.
    """
    _check_args(axis, skipna, numeric_only)

    if isinstance(data_frame, pd.Series):
        if axis != 0:
            raise ValueError("A Series only supports axis=0")
        dtype = data_frame.dtype
        if is_complex_dtype(dtype) or (numeric_only and not _is_max_numeric(dtype)):
            raise TypeError(f"Cannot compute max of Series with dtype {dtype}")
        try:
            return _max_of_values(data_frame.to_numpy(dtype=object), skipna)
        except TypeError as error:
            raise TypeError(f"Cannot compute max of Series: {error}") from None

    if not isinstance(data_frame, pd.DataFrame):
        raise TypeError("data_frame must be a pandas DataFrame or Series")

    keep = [i for i, dtype in enumerate(data_frame.dtypes)
            if (_is_max_numeric(dtype) if numeric_only else not is_complex_dtype(dtype))]
    if len(keep) != data_frame.shape[1]:
        if not numeric_only:
            bad = [str(data_frame.columns[i]) for i in range(data_frame.shape[1])
                   if i not in keep]
            raise TypeError(f"Cannot compute max of complex column(s): {bad}")
        data_frame = data_frame.iloc[:, keep]

    matrix = data_frame.to_numpy(dtype=object)
    if axis == 0:
        slices, index = matrix.T, data_frame.columns
    else:
        slices, index = matrix, data_frame.index

    results = []
    for label, values in zip(index, slices):
        try:
            results.append(_max_of_values(values, skipna))
        except TypeError as error:
            raise TypeError(f"Cannot compute max of {label!r}: {error}") from None

    if not results:
        return pd.Series([], index=index, dtype=float, name=None)
    return pd.Series(results, index=index, name=None)
