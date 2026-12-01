import sys

import pandas as pd
import matplotlib.pyplot as plt
from Helpers.load_dataset import load_dataset


def plot_hist(df: pd.DataFrame):
    """Plot one histogram per course (Arithmancy to Flying)."""
    courses = df.loc[:, 'Arithmancy':'Flying']
    fig, axes = plt.subplots(4, 4, figsize=(16, 12))
    for ax, col in zip(axes.flat, courses.columns):
        ax.hist(courses[col].dropna(), bins=20)
        ax.set_title(col, fontsize=9)
    for ax in axes.flat[len(courses.columns):]:
        ax.axis('off')
    fig.suptitle('Data Distribution')
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "../DATA/dataset_train.csv"
    try:
        data = load_dataset(path)
        plot_hist(data)
    except FileNotFoundError:
        print("File Not Found")
