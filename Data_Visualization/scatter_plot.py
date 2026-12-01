import sys
import pandas as pd
import matplotlib.pyplot as plt
from Helpers.load_dataset import load_dataset

HOUSE_COLORS = {
    'Gryffindor': 'tab:red',
    'Hufflepuff': 'gold',
    'Ravenclaw': 'tab:blue',
    'Slytherin': 'tab:green',
}


def plot_scatter(df: pd.DataFrame,
                 x: str = 'Astronomy',
                 y: str = 'Defense Against the Dark Arts'):
    """Scatter plot of two courses, coloured by house."""
    # correlation = df["Astronomy"].corr(
    # df["Defense Against the Dark Arts"])
    # corr_matrix = df.corr(numeric_only=True)
    # print(corr_matrix.loc['Astronomy'])
    # print(corr_matrix)
    fig, ax = plt.subplots(figsize=(8, 6))
    for house, group in df.groupby('Hogwarts House'):
        ax.scatter(group[x], group[y], s=12, alpha=0.6, label=house,
                   color=HOUSE_COLORS.get(house))
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f'{x} vs {y}')
    ax.legend()
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "../DATA/dataset_train.csv"
    try:
        data = load_dataset(path)
        plot_scatter(data)
    except FileNotFoundError:
        print("File Not Found")
