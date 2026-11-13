import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype


def _is_quantile_numeric(dtype) -> bool:
    return is_numeric_dtype(dtype) and not is_complex_dtype(dtype)


def _quantile_of_values(values: np.ndarray, q: float) -> float:
    """q-quantile of a 1D float array using linear interpolation.

    NaN are ignored. Empty or all-NaN input gives NaN.
    """
    values = np.sort(values[~np.isnan(values)])
    if values.size == 0:
        return np.nan
    pos = q * (values.size - 1)
    low = int(np.floor(pos))
    high = int(np.ceil(pos))
    return float(values[low] + (values[high] - values[low]) * (pos - low))


def _check_q(q):
    scalar = not isinstance(q, (list, tuple, np.ndarray, pd.Series))
    qs = [q] if scalar else list(q)
    for item in qs:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, float, np.integer, np.floating)):
            raise TypeError("q must be a number or a list of numbers")
        if not 0 <= item <= 1:
            raise ValueError("Percentiles should all be in the interval [0, 1]")
    return scalar, [float(item) for item in qs]


def cloned_quantile(
    data_frame: "pd.DataFrame | pd.Series",
    q=0.5,
    axis: int = 0,
    numeric_only: bool = False,
):
    """Quantile of a DataFrame or a Series, like pandas' ``quantile``.

    - q is a float in [0, 1] or a list of them; uses linear interpolation.
    - Series + scalar q -> float; Series + list -> Series indexed by q.
    - DataFrame + scalar q -> Series indexed by column (axis=0) or row (axis=1).
    - DataFrame + list -> DataFrame indexed by q.
    - NaN are skipped. numeric_only=True drops non-numeric columns; with
      False, a non-numeric column raises TypeError.
    """
    if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer)):
        raise TypeError("axis must be an int (0 or 1)")
    if axis not in (0, 1):
        raise ValueError(f"No axis named {axis}: axis must be 0 or 1")
    if not isinstance(numeric_only, (bool, np.bool_)):
        raise TypeError("numeric_only must be a bool")
    scalar, qs = _check_q(q)

    if isinstance(data_frame, pd.Series):
        if axis != 0:
            raise ValueError("A Series only supports axis=0")
        if not _is_quantile_numeric(data_frame.dtype):
            raise TypeError(f"Cannot compute quantile of Series with dtype {data_frame.dtype}")
        values = data_frame.to_numpy(dtype=float, na_value=np.nan)
        res = [_quantile_of_values(values, x) for x in qs]
        return res[0] if scalar else pd.Series(res, index=qs)

    if not isinstance(data_frame, pd.DataFrame):
        raise TypeError("data_frame must be a pandas DataFrame or Series")

    keep = [i for i, dtype in enumerate(data_frame.dtypes) if _is_quantile_numeric(dtype)]
    if len(keep) != data_frame.shape[1]:
        if not numeric_only:
            bad = [str(c) for i, c in enumerate(data_frame.columns) if i not in keep]
            raise TypeError(f"Cannot compute quantile of non-numeric column(s): {bad}")
        data_frame = data_frame.iloc[:, keep]

    matrix = data_frame.to_numpy(dtype=float, na_value=np.nan)
    slices = matrix.T if axis == 0 else matrix
    index = data_frame.columns if axis == 0 else data_frame.index
    table = [[_quantile_of_values(s, x) for s in slices] for x in qs]
    if scalar:
        return pd.Series(table[0], index=index, dtype=float, name=None)
    return pd.DataFrame(table, index=qs, columns=index, dtype=float)
