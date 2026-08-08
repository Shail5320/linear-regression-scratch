# ml-algos-scratch

Core ML algorithms implemented from scratch in raw NumPy — no `scikit-learn`, no autograd. Built to actually internalize *how* gradient descent and linear classifiers work mechanically, not just call `.fit()`.

## What's here

| File | Algorithm | What it's demonstrating |
|---|---|---|
| `linear_regression.py` | Batch Gradient Descent | Verbose per-epoch logging of the loss, gradients, and updated equation — built to *watch* convergence happen, not just get a final number |
| `mini_batch_descent.py` | Mini-Batch Gradient Descent | Shuffled batching (batch size 32) each epoch, splitting the update rule from full-batch GD into batch-wise updates |
| `stochastic_gradient_descent.py` | Stochastic Gradient Descent | Per-sample weight updates with shuffling each epoch, plotted epoch-by-epoch to visualize the noisier, faster convergence path vs. batch GD |
| `perceptron_classifier.py` | Perceptron (binary classifier) | Full mistake-driven weight update rule, converges early when a separating hyperplane is found, with a plotted decision boundary |
| `pizzaRegression.py` | Linear Regression (interactive) | Small CLI tool to visualize a dataset or train a regression line on it live — same batch GD core, wrapped for quick experimentation |

## Why no scikit-learn

Every optimizer here (batch, mini-batch, stochastic) is the *same* underlying update rule — the point of this repo is to see exactly where they diverge: batch GD updates once per epoch using the full dataset, mini-batch splits that into shuffled chunks, and SGD updates after every single sample. Writing each one out separately made the batch-size tradeoff (stability vs. speed vs. noise) concrete instead of theoretical.

The perceptron is the odd one out — a classifier, not a regressor — included to compare a *mistake-driven* update rule (only updates on misclassification) against the *gradient-driven* updates everywhere else.

## Note on data

These use small synthetic/toy datasets (8–20 points) by design — the goal was isolating the optimizer mechanics, not model performance on real data. For a full pipeline on a real 45K-row dataset, see [`last-mile-casestudy`](https://github.com/Shail5320/last-mile-casestudy).

## Running

```bash
pip install numpy matplotlib
python linear_regression.py          # logs every epoch to console
python perceptron_classifier.py      # trains + plots decision boundary
python pizzaRegression.py            # interactive: visualize or train
```

## What's next

- Vectorized GDA (Gaussian Discriminant Analysis) — LDA/QDA from scratch
- Logistic regression as a gradient-based classifier, to compare against the perceptron's mistake-driven rule
