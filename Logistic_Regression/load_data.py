import pandas as pd

def load_dataset(path: str) -> pd.DataFrame:
    """Load a CSV file into a DataFrame."""
    assert isinstance(path, str), "Path should be str"
    assert path.endswith("csv"), "Path should be .csv"
    return pd.read_csv(path)
