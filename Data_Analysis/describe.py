import pandas as pd
from count import cloned_count
from mean import cloned_mean
from std import cloned_std
from min import cloned_min
from max import cloned_max
def load_dataset(path: str) -> pd.DataFrame:
    """
    """
    assert isinstance(path, str), "Path should be str"
    assert path.endswith("csv"), "Path should be .csv"
    try:
        df = pd.read_csv(path)
        print(cloned_max(df))
        # df = pd.Series([], dtype=float)
        print(df.max())
        # print(cloned_mean(df))
        # print(cloned_mean(df['Arithmancy']))
        # print(cloned_count(df["Charms"]))
    except FileNotFoundError:
        print("File Not Found")


if __name__ == "__main__":
    load_dataset("../dataset_test.csv")
   