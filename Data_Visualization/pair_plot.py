import sys

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from Helpers.load_dataset import load_dataset

HOUSE_COLORS = {
    'Gryffindor': 'tab:red',
    'Hufflepuff': 'gold',
    'Ravenclaw': 'tab:blue',
    'Slytherin': 'tab:green',
}


def plot_pair(df: pd.DataFrame):
    """Pair plot (scatter plot matrix) of all courses, coloured by house.

    Off the diagonal: scatter plot of one course against another.
    On the diagonal: histogram of the course for each house.
    """
    courses = list(df.loc[:, 'Arithmancy':'Flying'].columns)
    grid = sns.pairplot(df, vars=courses, hue='Hogwarts House',
                        palette=HOUSE_COLORS, diag_kind='hist',
                        plot_kws={'s': 3, 'alpha': 0.5},
                        diag_kws={'alpha': 0.5},
                        height=1.6, corner=False)
    for ax in grid.axes.flat:
        ax.set_xlabel(ax.get_xlabel(), fontsize=7, rotation=45, ha='right')
        ax.set_ylabel(ax.get_ylabel(), fontsize=7, rotation=0, ha='right',
                      va='center')
        ax.set_xticks([])
        ax.set_yticks([])
    sns.move_legend(grid, 'center right', markerscale=4)
    grid.figure.suptitle('Pair plot', y=1.01)
    plt.show()


def plot_pair_manual(df: pd.DataFrame):
    """Same pair plot as plot_pair, written by hand with matplotlib only.

    This is what sns.pairplot does behind the scenes.
    """
    courses = list(df.loc[:, 'Arithmancy':'Flying'].columns)
    n = len(courses)
    fig, axes = plt.subplots(n, n, figsize=(2 * n, 2 * n))
    for i, y in enumerate(courses):
        for j, x in enumerate(courses):
            ax = axes[i, j]
            for house, group in df.groupby('Hogwarts House'):
                color = HOUSE_COLORS.get(house)
                if i == j:
                    ax.hist(group[x].dropna(), bins=15, alpha=0.5, color=color)
                else:
                    ax.scatter(group[x], group[y], s=1, alpha=0.4, color=color)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == n - 1:
                ax.set_xlabel(x, fontsize=7, rotation=45, ha='right')
            if j == 0:
                ax.set_ylabel(y, fontsize=7, rotation=0, ha='right', va='center')

    handles = [plt.Line2D([], [], marker='o', linestyle='', color=color,
                          label=house)
               for house, color in HOUSE_COLORS.items()]
    fig.legend(handles=handles, loc='center right', title='Hogwarts House')
    fig.suptitle('Pair plot')
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "../DATA/dataset_train.csv"
    try:
        data = load_dataset(path)
        # plot_pair(data)
        plot_pair_manual(data)
    except FileNotFoundError:
        print("File Not Found")
