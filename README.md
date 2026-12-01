# DSLR: Hogwarts House Classifier with Logistic Regression

A from-scratch **logistic regression** classifier that predicts a student's Hogwarts house
(Gryffindor, Hufflepuff, Ravenclaw, Slytherin) from their course grades.

The project is built without machine-learning libraries. The model, the gradient
descent variants, and the statistics are implemented with NumPy and pandas only.

---

## Table of contents

1. [Project structure](#project-structure)
2. [Quick start](#quick-start)
3. [The dataset](#the-dataset)
4. [Data analysis (`Data_Analysis/`)](#data-analysis-data_analysis)
5. [Data visualization (`Data_Visualization/`)](#data-visualization-data_visualization)
6. [Feature selection and correlation](#feature-selection-and-correlation)
7. [Logistic regression](#logistic-regression)
8. [Gradient descent: GD, SGD, mini-batch](#gradient-descent-gd-sgd-mini-batch)
9. [Results](#results)
10. [Helpers and environment](#helpers-and-environment)
11. [References](#references)

---

## Project structure

```
DSLR/
├── DATA/                    # dataset_train.csv, dataset_test.csv, houses.csv (output)
├── Data_Analysis/          # from-scratch statistics: count, mean, std, var, quantile, describe, covar...
├── Data_Visualization/     # histogram.py, scatter_plot.py, pair_plot.py
├── Helpers/                # load_dataset() shared by every script
├── Logistic_Regression/    # the model (log_reg.py) and train / predict / test scripts
├── __Plots/                # images used in this README
└── README.md
```

---

## Quick start

Run everything from `Logistic_Regression/`, because the data paths are relative to it.

```bash
cd Logistic_Regression

# 1. Train: learns one weight vector per house and saves weights.json
python3 logreg_train.py ../DATA/dataset_train.csv

# 2. Predict: reads dataset_test.csv, writes DATA/houses.csv
python3 logreg_predict.py

# 3. Describe / plot (from the Data_Analysis and Data_Visualization folders)
python3 ../Data_Analysis/describe.py ../DATA/dataset_train.csv
python3 ../Data_Visualization/histogram.py ../DATA/dataset_train.csv
python3 ../Data_Visualization/scatter_plot.py ../DATA/dataset_train.csv
python3 ../Data_Visualization/pair_plot.py ../DATA/dataset_train.csv
```

The `Helpers` import works when `PYTHONPATH` includes the project root (see
[Helpers and environment](#helpers-and-environment)).

---

## The dataset

`DATA/dataset_train.csv` has **1600 students**. Each row has:

| Column group | Columns | Meaning |
|---|---|---|
| Label | `Hogwarts House` | The house to predict (4 classes) |
| Personal info | `First Name`, `Last Name`, `Birthday`, `Best Hand` | Not used for prediction |
| **Courses (features)** | `Arithmancy` … `Flying` (13 columns) | Numeric grades |

House counts in the training set: Hufflepuff 529, Ravenclaw 443, Gryffindor 327, Slytherin 301.

Some grades are missing (30 to 43 per course). They are handled in
[Normalization](#normalization-and-missing-values).

---

## Data analysis (`Data_Analysis/`)

Each statistic is a from-scratch version of the matching pandas function, so you can see how
it works. `describe.py` combines them into a summary table.

| File | Function | What it computes | Formula |
|---|---|---|---|
| `count.py` | `cloned_count` | Non-missing values per column | count of non-NaN cells |
| `mean.py` | `cloned_mean` | Average, ignoring missing values | Σx / n |
| `variance.py` | `cloned_var` | Spread around the mean (sample, `ddof=1`) | Σ(x − x̄)² / (n − 1) |
| `std.py` | `cloned_std` | Standard deviation = √variance | √var |
| `min.py` / `max.py` | `cloned_min` / `cloned_max` | Smallest and largest value | |
| `quantile.py` | `cloned_quantile` | Value below which a fraction *q* of data falls (linear interpolation) | used for 25%, 50%, 75% |
| `covar.py` | `cloned_cov` | Covariance between columns, pairwise | Σ(x − x̄)(y − ȳ) / (n − 1) |
| `describe.py` | `cloned_describe` | Summary table: count, mean, std, var, min, quartiles, max, range, IQR | |

### Running `describe`

```bash
python3 ../Data_Analysis/describe.py ../DATA/dataset_train.csv
```

It prints one row per statistic and one column per course. Two rows matter most for later
decisions: **std** shows how spread out a course is, and **IQR** (75% − 25%) shows the middle
spread without outliers.

---

## Data visualization (`Data_Visualization/`)

Plots are the first step: they show which courses separate the houses and which courses
move together.

### Histograms: how each course is distributed

![Histogram of every course](__Plots/histo.png)

*`histogram.py`: one histogram per course, all 13 courses.*

**What to see:**
- Many courses (Astronomy, Herbology, Defense Against the Dark Arts, Divination, Muggle Studies,
  Ancient Runes, History of Magic, Transfiguration, Charms, Flying) have **two peaks**.
  The students in one house score high and those in another score low, so these courses separate the houses well.
- Arithmancy, Potions and Care of Magical Creatures look like a **single bell curve**.
  They separate the houses poorly.

### Pair plot: every course against every other course

![Pair plot of all courses, coloured by house](__Plots/pair_plt.png)

*`pair_plot.py`: the diagonal shows each course's histogram per house. Each off-diagonal cell is
one course plotted against another, coloured by house.*

**What to see:**
- A cell where the four colours form **clearly separated clusters** means those two courses
  together split the houses well (for example Astronomy vs Herbology).
- A cell where the points lie on a **straight line** means the two courses carry the same
  information (see Astronomy vs Defense Against the Dark Arts below).

### Scatter plot: one pair of courses in detail

![Astronomy vs Defense Against the Dark Arts](__Plots/scatt.png)

*`scatter_plot.py`: Astronomy (x) against Defense Against the Dark Arts (y), coloured by house.*

Every point sits on one straight line that goes down to the right. Astronomy and Defense Against
the Dark Arts are **perfectly negatively correlated**. Knowing one tells you the other exactly.
This is why the training code drops Defense Against the Dark Arts (see the next section).

---

## Feature selection and correlation

### What correlation means

The **correlation coefficient** (Pearson's *r*) measures how strongly two courses move together, on a scale from −1 to +1:

- **+1**: when one goes up, the other always goes up (a perfect straight line sloping up).
- **0**: no linear relationship.
- **−1**: when one goes up, the other always goes down (a perfect straight line sloping down).

$$
r_{xy} = \frac{\operatorname{cov}(x, y)}{\sigma_x \, \sigma_y}
       = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_i (x_i - \bar{x})^2}\,\sqrt{\sum_i (y_i - \bar{y})^2}}
$$

`covar.py` computes the numerator (the covariance), and `std.py` provides the denominator.
Missing values are dropped **pair by pair**: a pair of courses uses only the students whose
grades are present in both.

### How we found the relationships

1. **Compute the correlation matrix** for the 13 courses (pairwise, missing values skipped).
2. **Rank the pairs** by absolute correlation, so strong relationships in either direction rank high.
3. **Confirm visually** with a scatter plot. A high *r* can hide a non-linear shape, so the plot
   is the check.
4. **Decide what to keep.** When two features are almost the same, keeping both adds no information.

The strongest pairs in `dataset_train.csv`:

| Pair | r | Interpretation |
|---|---|---|
| Astronomy / Defense Against the Dark Arts | **−1.000** | Identical information; one is dropped |
| History of Magic / Flying | −0.896 | Strong negative link |
| Transfiguration / Flying | −0.874 | Strong negative link |
| History of Magic / Transfiguration | +0.849 | Strong positive link |
| Muggle Studies / Charms | +0.848 | Strong positive link |
| Herbology / Charms | +0.747 | Strong positive link |

The weakest pairs are essentially uncorrelated, for example Arithmancy / Transfiguration (r = −0.005)
and Potions / Care of Magical Creatures (r = +0.004). These courses bring independent information.

### Decision

- **Astronomy vs Defense Against the Dark Arts (r = −1.0)**: Defense Against the Dark Arts is dropped
  in `logreg_train.py`, `test.py` and `logreg_predict.py`, because it carries no extra information.
- The remaining 12 courses are used as features.

---

## Logistic regression

Linear regression predicts a number. Logistic regression predicts a **probability**, and here it
predicts whether a student belongs to one house.

### Step 1: linear score

For a student with features **x** (a vector of course grades), compute a weighted sum:

$$
z = \mathbf{w}^{\top}\mathbf{x} + b
$$

`w` is the weight vector (one weight per course) and `b` is the intercept (bias). This is
`Calc_prediction` in `log_reg.py`.

### Step 2: sigmoid turns the score into a probability

The sigmoid squashes any real number into the range (0, 1):

$$
\hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

`Calc_sgmoid` in `log_reg.py`. A large positive `z` gives a probability near 1, a large negative
`z` gives a probability near 0, and `z = 0` gives 0.5.

### Step 3: the loss we minimize

Logistic regression minimizes the **log loss** (binary cross-entropy):

$$
L(\mathbf{w}, b) = -\frac{1}{n}\sum_{i=1}^{n}\Big[\,y_i \log \hat{p}_i + (1 - y_i)\log(1 - \hat{p}_i)\Big]
$$

The loss is small when the probability is high for the true class and low otherwise.

### Step 4: gradients

The gradient of the loss has a simple form. Let `error = p̂ − y`:

$$
\frac{\partial L}{\partial \mathbf{w}} = \frac{1}{n}\,\mathbf{X}^{\top}(\hat{\mathbf{p}} - \mathbf{y})
\qquad
\frac{\partial L}{\partial b} = \frac{1}{n}\sum_i (\hat{p}_i - y_i)
$$

This is `Calc_gradients` in `log_reg.py`. Gradient descent moves the parameters against this gradient.

### Normalization and missing values

Courses have very different scales (Arithmancy is in the tens of thousands, Charms is around −250).
Gradient descent converges much faster when every feature has mean 0 and standard deviation 1:

$$
x' = \frac{x - \mu}{\sigma}
$$

- `normalized_X` computes `μ` and `σ` per course, **ignoring missing values**. These are saved so the
  test set is scaled with the same numbers.
- Missing values become `0`, which is the mean after scaling.
- A standard deviation of `0` is replaced with `1`, so there is never a divide-by-zero.

### One-vs-all: four houses from a two-class model

Logistic regression is binary (yes or no), but there are four houses. We use **one-vs-all**:

1. For each house, train a classifier that answers "is this student in house X?"
   (the label is `1` for house X and `0` for the rest).
2. To predict, run all four classifiers and pick the house with the **highest probability**
   (`predict` uses `argmax`).

With `fit` we train four `(weights, intercept)` pairs and save them in `weights.json`
together with the normalization `mean` and `std`.

---

## Gradient descent: GD, SGD, mini-batch

Gradient descent repeatedly moves the weights a little in the direction that lowers the loss:

$$
\mathbf{w} \leftarrow \mathbf{w} - \alpha\,\nabla_{\mathbf{w}} L
\qquad
b \leftarrow b - \alpha\,\nabla_{b} L
$$

`α` is the **learning rate** (`lr`, default `0.1`). The three variants differ in **how much data
they use for each update**. One **epoch** is one full pass over the training set.

| Variant | `gd_algo` | Data per update | Updates per epoch | Behaviour |
|---|---|---|---|---|
| **Batch GD** | `"gd"` | All *n* samples | 1 | Smooth and stable, but slow for large data |
| **Stochastic GD** | `"sgd"` | 1 sample | *n* | Very noisy, fast per step, can escape flat regions |
| **Mini-batch GD** | `"mbgd"` | `batch_size` samples (default 32) | *n* / `batch_size` | Balance between the two |

### Batch gradient descent (`_gd_epoch`)

Use the gradient of the **whole** training set, then take one step:

$$
\mathbf{w} \leftarrow \mathbf{w} - \alpha \cdot \frac{1}{n}\mathbf{X}^{\top}(\hat{\mathbf{p}} - \mathbf{y})
$$

Each epoch gives one precise but expensive update.

### Stochastic gradient descent (`_sgd_epoch`)

Shuffle the data, then update **after every single sample**:

$$
\mathbf{w} \leftarrow \mathbf{w} - \alpha \,(\hat{p}_i - y_i)\,\mathbf{x}_i
$$

Each update is cheap, so the model moves quickly. The path is noisy, because one sample
does not represent the whole dataset. The noise can help the model leave shallow areas of the loss.
See [Stochastic gradient descent (Wikipedia)](https://en.wikipedia.org/wiki/Stochastic_gradient_descent).

### Mini-batch gradient descent (`_mbgd_epoch`)

Shuffle the data, split it into chunks of `batch_size`, and update **once per chunk**:

$$
\mathbf{w} \leftarrow \mathbf{w} - \alpha \cdot \frac{1}{|B|}\sum_{i \in B}(\hat{p}_i - y_i)\,\mathbf{x}_i
$$

where `B` is the current chunk. Averaging over a chunk gives a more stable direction than
SGD, and the updates are more frequent than batch GD. Vectorized NumPy operations make each chunk cheap.

### Which one to use?

| Situation | Choice |
|---|---|
| Small dataset (like this one, 1600 rows) | Batch GD is fine and most stable |
| Very large dataset | Mini-batch GD: fast and stable |
| Online learning (data arrives one row at a time) | SGD |

The training script uses the default `gd_algo="gd"`. To try the others, change the argument in
`Logistic_Regression(gd_algo="sgd")` or `gd_algo="mbgd"`.

---

## Results

### Accuracy and precision

Measured on `dataset_train.csv` with the saved `weights.json`:

| Metric | Value |
|---|---|
| **Accuracy** | **98.19 %** |
| Precision: Gryffindor | 98.76 % |
| Precision: Hufflepuff | 97.95 % |
| Precision: Ravenclaw | 97.53 % |
| Precision: Slytherin | 98.99 % |

- **Accuracy** = correct predictions / all predictions.
- **Precision** for a house = true positives / all students predicted to be in that house.
  A high precision means few students are wrongly assigned to that house.

> These numbers are measured on the **training set**, so they show how well the model fits the
> data it was trained on. A fair estimate of performance needs a held-out set with known labels.

---

## Helpers and environment

`Helpers/load_dataset.py` provides one function, `load_dataset(path)`. It checks the path is a
`.csv` file and returns a pandas DataFrame. `Helpers/__init__.py` re-exports it, so every script can
write:

```python
from Helpers import load_dataset
```

For this import to work from any folder, the project root must be on Python's path. Two options:

- **`.env` file (recommended for this repo)**: `.env` sets `PYTHONPATH` to the project root.
  VS Code reads it through `.vscode/settings.json`.
- **Shell**: `set -a; source .env; set +a` before running a script.

`.env` and `.vscode/` are kept out of git through `.gitignore`.

---

## References

- Logistic regression: [Wikipedia](https://en.wikipedia.org/wiki/Logistic_regression),
  [Understanding Logistic Regression: A Beginner's Guide (Medium)](https://medium.com/@novus_afk/understanding-logistic-regression-a-beginners-guide-73f148866910)
- Stochastic gradient descent: [Wikipedia](https://en.wikipedia.org/wiki/Stochastic_gradient_descent),
  [Stochastic Gradient Descent: A Basic Explanation (Medium)](https://mohitmishra786687.medium.com/stochastic-gradient-descent-a-basic-explanation-cbddc63f08e0)
- Mini-batch gradient descent: [Mini-Batch Gradient Descent: A Comprehensive Guide (Medium)](https://medium.com/@lomashbhuva/mini-batch-gradient-descent-a-comprehensive-guide-ba27a6dc4863)
