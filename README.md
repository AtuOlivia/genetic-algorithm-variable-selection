# Genetic Algorithm for Variable Selection

A Python package implementing genetic algorithms for variable selection in predictive modeling.

## Features

- **10-fold cross-validated R²** as the fitness metric
- **Sparsity penalty** to encourage sparse solutions
- **Parallel processing** support for fitness evaluation
- **Customizable prediction models** (default: OLS with intercept)
- **Early stopping** mechanism
- **Fitness caching** to avoid redundant computations
- **Comprehensive parameter control** for GA behavior

## Installation

```bash
# Install the package
pip install -e .

# Optional: For running examples with custom models (Ridge, Lasso, RandomForest, etc.)
pip install scikit-learn
```

## Quick Start

```python
import numpy as np
from GA import select

# Generate example data
rng = np.random.default_rng(0)
X = rng.normal(size=(200, 10))
beta = np.zeros(10)
beta[[1, 4, 7]] = [2.0, -1.5, 1.0]
y = X @ beta + rng.normal(scale=1.0, size=200)

# Run genetic algorithm
result = select(X, y, penalty=0.1, pop_size=40, n_gen=30, random_state=1)

# Check results
print(f"Selected features: {result['selected']}")
print(f"Number of selected features: {result['n_selected']}")
print(f"CV R²: {result['R2']:.4f}")
print(f"Penalized R²: {result['R2pen']:.4f}")
```

## Usage

### Basic Usage

```python
result = select(X, y)
```

### With Custom Parameters

```python
result = select(
    X, y,
    penalty=0.1,        # Sparsity penalty (lambda)
    pop_size=50,        # Population size
    n_gen=50,           # Number of generations
    cv=10,              # Number of CV folds
    random_state=42,    # For reproducibility
    n_workers=4,        # Parallel workers
)
```

### Using Custom Prediction Models

You can specify a custom prediction model class that follows the scikit-learn API:

```python
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor

# Use Ridge regression
result = select(X, y, model_class=Ridge, penalty=0.1)

# Use Lasso
result = select(X, y, model_class=Lasso, penalty=0.1)

# Use Random Forest
result = select(X, y, model_class=RandomForestRegressor, penalty=0.1)
```

**Note:** When using models with built-in regularization (e.g., Ridge, Lasso), the `penalty` parameter helps encourage sparsity in feature selection, even if the model itself doesn't enforce it.

## Parameters

### Required Parameters
- `X`: Predictor matrix, shape (n_samples, n_features)
- `y`: Response vector, shape (n_samples,)

### Key Parameters
- `penalty` (float, default=0): Sparsity penalty strength. Penalized fitness = R²_cv - penalty × (k/p), where k is number of selected features and p is total features.
- `pop_size` (int, default=50): Population size
- `n_gen` (int, default=50): Number of generations

### Optional Parameters
- `cv` (int, default=10): Number of cross-validation folds
- `random_state` (int or None, default=None): Random seed for reproducibility
- `n_workers` (int, default=1): Number of parallel workers for fitness evaluation
- `model_class` (class or None, default=None): Custom prediction model class (must follow scikit-learn API). If None, uses OLS with intercept.
- `init_p` (float, default=0.5): Probability of selecting each feature at initialization
- `elitism` (int, default=2): Number of best individuals carried over unchanged
- `tournament_k` (int, default=3): Tournament size for selection (≥2)
- `crossover_rate` (float, default=0.9): Probability of applying crossover
- `mutation_rate` (float or None, default=None): Per-gene mutation probability. If None, uses 1/p
- `max_features` (int or None, default=None): Maximum number of selected features
- `min_features` (int, default=0): Minimum number of selected features
- `early_stop_rounds` (int or None, default=10): Early stopping patience. None disables early stopping
- `early_stop_tol` (float, default=1e-6): Improvement tolerance for early stopping
- `return_history` (bool, default=True): Whether to return per-generation history

## Output

The function returns a dictionary with the following keys:

- `selected`: Binary array (0/1) indicating selected features
- `R2`: Best cross-validated R² (unpenalized)
- `R2pen`: Best penalized cross-validated R²
- `n_selected`: Number of selected features
- `best_gen`: Generation where best solution was found
- `config`: Dictionary of all configuration parameters
- `history` (optional): Dictionary with per-generation statistics:
  - `best_R2`: Best R² per generation
  - `best_R2pen`: Best penalized R² per generation
  - `mean_R2pen`: Mean penalized R² per generation
  - `best_k`: Number of features in best solution per generation

## Fitness Metric

The fitness metric is the **10-fold cross-validated R²**:

```
R²_cv = 1 - SSE_cv / SST
```

where:
- `SSE_cv` is the summed squared prediction error across all CV folds
- `SST` is the total sum of squares around the mean of y

The penalized fitness is:

```
R²pen = R²_cv - penalty × (k / p)
```

where:
- `k` is the number of selected predictors
- `p` is the total number of predictors

## Examples

### Example 1: Basic Variable Selection

```python
import numpy as np
from GA import select

# Simulate data with known important features
rng = np.random.default_rng(42)
X = rng.normal(size=(100, 20))
beta = np.zeros(20)
beta[[2, 5, 8]] = [1.5, -1.0, 0.8]
y = X @ beta + rng.normal(scale=0.5, size=100)

# Run GA
result = select(X, y, penalty=0.1, pop_size=30, n_gen=20, random_state=42)

print(f"True important features: [2, 5, 8]")
print(f"Selected features: {np.where(result['selected'])[0]}")
print(f"R²: {result['R2']:.4f}")
```

### Example 2: Using Different Prediction Models

```python
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor

# Try different models
models = {
    'OLS': None,
    'Ridge': Ridge,
    'Lasso': Lasso,
    'RandomForest': RandomForestRegressor
}

for name, model_class in models.items():
    result = select(X, y, model_class=model_class, penalty=0.1, n_gen=20)
    print(f"{name}: {result['n_selected']} features, R²={result['R2']:.4f}")
```

### Example 3: Baseball Data

```python
import numpy as np
import pandas as pd
from GA import select

# Load baseball data
data = pd.read_csv('baseball.dat', sep=r'\s+')
X = data.drop('salary', axis=1).values
y = data['salary'].values

# Run genetic algorithm with sparsity penalty
result = select(X, y, penalty=0.05, pop_size=50, n_gen=50, random_state=42)

# Display results
feature_names = data.drop('salary', axis=1).columns
selected_features = feature_names[result['selected'].astype(bool)]
print(f"Selected {result['n_selected']} features:")
print(selected_features.tolist())
print(f"CV R²: {result['R2']:.4f}")
print(f"Penalized R²: {result['R2pen']:.4f}")
```

## Testing

This repository includes:

- **Unit tests via `pytest`**: Comprehensive test suite covering:
  - Interface validation and output format
  - Required parameters verification
  - Error handling for invalid inputs
  - Known truth testing (verifying feature selection on simulated data)
  - R² value range validation
  - Parallel processing functionality
  - R² calculation formula verification
  - Sparsity penalty effectiveness

- **Performance assessment script `assess.py`**: Diabetes dataset evaluation including:
  - Basic GA run with default parameters
  - Parallel speedup comparison (single vs multi-threaded)
  - Penalty effect comparison (demonstrating sparsity control)

- **Baseball demo script `baseball_test.py`**: Demonstrates GA on baseball salary data

### One-command test runner (recommended)

From the project root (the directory containing `GA/` and `run_all_test.sh`), run:

```bash
chmod +x run_all_test.sh
./run_all_test.sh
```

## Implementation Details

### Core Implementation

- **Default model**: OLS with intercept (implemented using numpy.linalg.lstsq)
- **Vectorization**: Operations within a generation are vectorized where possible
- **Early stopping**: Stops if no improvement for `early_stop_rounds` generations

### Advanced Features

- **Fitness caching**: Fitness evaluations are cached for repeated feature masks across generations, avoiding redundant computations and significantly improving performance
- **Mask repair**: Automatically ensures selected features always satisfy `min_features` and `max_features` constraints
- **Thread-safe parallelization**: Uses ThreadPoolExecutor for parallel fitness evaluation, avoiding memory overhead from multiprocessing while enabling speedup on large datasets

## Requirements

### Required

- Python >= 3.8
- numpy

### Optional

- scikit-learn (required only if using custom models via `model_class` parameter, e.g., Ridge, Lasso, RandomForest)




## Team Contributions

Our team divided the work into three main phases and roles:

- **Candy Zhang** (Core Foundation & GA Operators): Designed and implemented the core `select()` workflow, including chromosome encoding (binary feature masks) and all GA operators (population initialization with stabilizers, tournament selection, uniform crossover, mutation, elitism, and mask repair for min/max feature constraints), along with the default modeling and fitness pipeline using OLS with intercept and the required 10-fold cross-validated R² = 1 - SSE/SST.

- **Sixian Liu** (Optimization & Interface): Focused on API standardization (ensuring compliance with the instructor template requirements for inputs/outputs), documentation improvements (including comprehensive docstrings and examples), performance optimizations (implementing fitness caching and thread-based parallel evaluation via `n_workers`), and extending the interface with an optional `model_class` hook to support scikit-learn-compatible models while maintaining OLS as the default.

- **Tong An** (Testing & Integration): Built comprehensive pytest-based unit and integration tests, verified error handling (e.g., ValueError on invalid inputs), validated end-to-end performance with the provided diabetes assessment script (`assess.py`) and a dedicated baseball demo using `baseball.dat`, and integrated the workflow into a one-command script (`run_all_test.sh`) that runs pytest, `assess.py`, and the baseball demo, ensuring the repository is easy to evaluate and reproduce.



## License

BSD-3-Clause
