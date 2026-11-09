import pandas as pd
from count import cloned_count
from mean import cloned_mean
def load_dataset(path: str) -> pd.DataFrame:
    """
    """
    assert isinstance(path, str), "Path should be str"
    assert path.endswith("csv"), "Path should be .csv"
    try:
        df = pd.read_csv(path)
        print(df['Arithmancy'].mean())
        print("(------)")
        print(cloned_mean(df['Arithmancy']))
        # print(cloned_count(df["Charms"]))
    except FileNotFoundError:
        print("File Not Found")


if __name__ == "__main__":
    load_dataset("../dataset_test.csv")
   