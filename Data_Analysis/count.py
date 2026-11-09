import numpy as np
import pandas as pd
from pandas import Series
from pandas.api.types import is_bool_dtype, is_numeric_dtype


def cloned_count(data_frame: pd.DataFrame, axis: int = 0,
                 numeric_only: bool = False) -> Series:
    """Count non-null cells per column (axis=0) or per row (axis=1)."""
    if isinstance(data_frame, pd.Series):
        if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer)):
            raise TypeError("axis must be an int (0 or 1)")
        if axis != 0:
            raise ValueError("A Series only supports axis=0")
        if not isinstance(numeric_only, (bool, np.bool_)):
            raise TypeError("numeric_only must be a bool")
        if numeric_only and (not is_numeric_dtype(data_frame.dtype)
                             or is_bool_dtype(data_frame.dtype)):
            return 0
        return int((~data_frame.isna().to_numpy(dtype=bool)).sum())
    if not isinstance(data_frame, pd.DataFrame):
        raise TypeError("data_frame must be a pandas DataFrame or Series")
    if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer)):
        raise TypeError("axis must be an int (0 or 1)")
    if axis not in (0, 1):
        raise ValueError(f"No axis named {axis}: axis must be 0 or 1")
    if not isinstance(numeric_only, (bool, np.bool_)):
        raise TypeError("numeric_only must be a bool")

    if numeric_only:
        keep = [i for i, dtype in enumerate(data_frame.dtypes)
                if is_numeric_dtype(dtype) and not is_bool_dtype(dtype)]
        data_frame = data_frame.iloc[:, keep]

    not_null = ~data_frame.isna().to_numpy(dtype=bool)

    if axis == 0:
        counts = not_null.sum(axis=0)
        index = data_frame.columns
    else:
        counts = not_null.sum(axis=1)
        index = data_frame.index

    return Series(counts, index=index, dtype="int64", name=None)
