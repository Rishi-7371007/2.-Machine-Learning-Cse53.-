# Machine Learning — CSE 53

## Experiment: Linear Regression using Gradient Descent

Dataset: X = [1, 2, 3, 4], Y = [3, 4, 6, 7].
Initial intercept and slope: 0. Learning rate: 0.01. Iterations: 3.

The algorithm minimizes mean squared error using simultaneous batch gradient updates.

| Iteration | Intercept (w0) | Slope (w1) |
|---|---:|---:|
| 1 | 0.1000000 | 0.2850000 |
| 2 | 0.1837500 | 0.5222500 |
| 3 | 0.2539625 | 0.7197250 |

Final regression line: y = 0.2539625 + 0.719725x.

## Run

```bash
pip install -r requirements.txt
python gradient_descent.py
```

The script prints the updated parameters and MSE, displays all three regression lines and saves the plot as regression_plot.png.

![Regression plot](regression_plot.png)

Plot key: black dots = observed data; blue, orange and green lines = iterations 1, 2 and 3 respectively.
