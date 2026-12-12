# Project 2 — Sparse movement classification with Lasso

This project uses Lasso to classify movement signatures into 25 classes from 93,754 features. The [notebook](Project2_Lasso.ipynb) explores how the regularization penalty affects both classification error and the number of features used.

## Run the notebook

1. Make sure Git LFS is installed. From this project directory, download the feature matrices and install the Python dependencies:

   ```sh
   git lfs pull
   python -m pip install jupyter numpy scikit-learn matplotlib threadpoolctl
   ```

2. Launch Jupyter with `python -m jupyter notebook`. Open `Project2_Lasso.ipynb` and run all cells.

Keep the four data files beside the notebook.

| Files | Contents |
| --- | --- |
| `xtrain.txt`, `ytrain.txt` | 125 training observations, five per class, and their labels |
| `xtest.txt`, `ytest.txt` | 100 held-out observations and their labels |

## Method

The notebook standardizes features within each training fold, fits one Lasso model per class, and predicts the class with the highest score. During fitting, it scans all features for violations of the Lasso optimality condition and adds candidates to a smaller working set. This avoids building a dense feature-by-feature Gram matrix.

Five-fold stratified cross-validation selects the penalty. Among settings within one percentage point of the lowest mean validation error, the notebook chooses the one that uses the fewest features on average. It then refits on all 125 training observations and evaluates on the held-out set.

## Results

| Metric | Recorded result |
| --- | ---: |
| Selected penalty (α) | 0.01 |
| Mean cross-validation error | 57.6% |
| Mean features selected per fold | 972.8 |
| Held-out accuracy | 45.0% (45 of 100) |
| Features selected after refitting | 1,111 of 93,754 (1.19%) |

The fitted model used about 1.2% of the available features. With five training observations per class, the set of selected features may vary across samples.
