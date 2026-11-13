import numpy as np
import pandas as pd
from pandas.api.types import is_complex_dtype, is_numeric_dtype
from mean import _check_args


def _is_cov_numeric(dtype) -> bool:
    return is_numeric_dtype(dtype) and not is_complex_dtype(dtype)


def _pair_cov(x: np.ndarray, y: np.ndarray, min_periods: int, ddof: int) -> float:
    """Covariance of two float vectors over the positions where both are present."""
    mask = ~(np.isnan(x) | np.isnan(y))
    n = int(mask.sum())
    if n < min_periods or n - ddof <= 0:
        return np.nan
    x, y = x[mask], y[mask]
    return float(((x - x.mean()) * (y - y.mean())).sum() / (n - ddof))


def _cov_matrix(values: np.ndarray, min_periods: int, ddof: int) -> np.ndarray:
    """Pairwise covariance matrix of the columns of a 2D float array."""
    k = values.shape[1]
    out = np.full((k, k), np.nan)
    for i in range(k):
        for j in range(i, k):
            out[i, j] = out[j, i] = _pair_cov(values[:, i], values[:, j],
                                              min_periods, ddof)
    return out


def cloned_cov(
    data_frame: "pd.DataFrame | pd.Series",
    other: "pd.Series | None" = None,
    min_periods: "int | None" = None,
    ddof: int = 1,
    numeric_only: bool = False,
):
    """Covariance of a DataFrame (-> matrix) or of two Series (-> float).

    Behaves like pandas' ``DataFrame.cov`` / ``Series.cov``:
    - DataFrame: pairwise covariance of all columns, as a DataFrame with the
      column labels on both axes. ``other`` must not be given.
    - Series: covariance with ``other`` (required), aligned on the index.
    - Missing values are dropped pairwise: each pair uses only the rows where
      both values are present.
    - ddof is the divisor offset: n - ddof (1 = sample, 0 = population).
    - min_periods is the minimum number of paired observations needed for a
      result, otherwise NaN. Pairs with n - ddof <= 0 also give NaN.
    - numeric_only=True drops non-numeric columns; with False, a non-numeric
      column raises TypeError.
    """
    _check_args(0, True, numeric_only)
    if isinstance(ddof, (bool, np.bool_)) or not isinstance(ddof, (int, np.integer)):
        raise TypeError("ddof must be an int")
    if min_periods is None:
        min_periods = 1
    elif isinstance(min_periods, (bool, np.bool_)) or not isinstance(min_periods, (int, np.integer)):
        raise TypeError("min_periods must be an int or None")

    if isinstance(data_frame, pd.Series):
        if not isinstance(other, pd.Series):
            raise TypeError("other must be a pandas Series")
        for s in (data_frame, other):
            if not _is_cov_numeric(s.dtype):
                raise TypeError(f"Cannot compute cov of Series with dtype {s.dtype}")
        left, right = data_frame.align(other, join="inner")
        return _pair_cov(left.to_numpy(dtype=float, na_value=np.nan),
                         right.to_numpy(dtype=float, na_value=np.nan),
                         min_periods, ddof)

    if not isinstance(data_frame, pd.DataFrame):
        raise TypeError("data_frame must be a pandas DataFrame or Series")
    if other is not None:
        raise TypeError("other is only valid when data_frame is a Series")

    keep = [i for i, dtype in enumerate(data_frame.dtypes) if _is_cov_numeric(dtype)]
    if len(keep) != data_frame.shape[1]:
        if not numeric_only:
            bad = [str(data_frame.columns[i]) for i in range(data_frame.shape[1])
                   if i not in keep]
            raise TypeError(f"Cannot compute cov of non-numeric column(s): {bad}")
        data_frame = data_frame.iloc[:, keep]

    values = data_frame.to_numpy(dtype=float, na_value=np.nan)
    return pd.DataFrame(_cov_matrix(values, min_periods, ddof),
                        index=data_frame.columns, columns=data_frame.columns)
