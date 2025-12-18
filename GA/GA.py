"""
Genetic algorithm (GA) for variable selection.

Primary public entry point: select(X, y, ...)

Fitness metric:
    10-fold cross-validated R^2:
        R2_cv = 1 - SSE_cv / SST
    where SSE_cv is summed squared prediction error across folds, and
    SST is total sum of squares around mean(y).

Sparsity penalty:
    R2pen = R2_cv - penalty * (k / p)
    where k is # selected predictors, p is total predictors.

Notes
-----
- Default prediction model: OLS with intercept (when model_class=None).
- Custom prediction models can be specified via model_class parameter
  (must follow scikit-learn API: fit(X, y) and predict(X) methods).
- Caches fitness evaluations for repeated masks across generations.
- Parallelism uses threads (n_workers) to avoid copying X/y to subprocesses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List, Type, Any

import numpy as np


@dataclass(frozen=True)
class _GAConfig:
    penalty: float
    pop_size: int
    n_gen: int
    cv: int
    random_state: Optional[int]
    n_workers: int
    init_p: float
    elitism: int
    tournament_k: int
    crossover_rate: float
    mutation_rate: float
    max_features: Optional[int]
    min_features: int
    early_stop_rounds: Optional[int]
    early_stop_tol: float
    model_class: Optional[Type[Any]]


def select(
    X,
    y,
    penalty: float = 0,
    pop_size: int = 50,
    n_gen: int = 50,
    *,
    cv: int = 10,
    random_state: Optional[int] = None,
    n_workers: int = 1,
    model_class: Optional[Type[Any]] = None,
    init_p: float = 0.5,
    elitism: int = 2,
    tournament_k: int = 3,
    crossover_rate: float = 0.9,
    mutation_rate: Optional[float] = None,
    max_features: Optional[int] = None,
    min_features: int = 0,
    early_stop_rounds: Optional[int] = 10,
    early_stop_tol: float = 1e-6,
    return_history: bool = True,
) -> Dict:
    """
    Run a genetic algorithm for variable selection.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Predictor matrix.
    y : array-like, shape (n_samples,) or (n_samples, 1)
        Response vector.
    penalty : float, default=0
        Sparsity penalty strength. Penalized fitness:
        R2pen = R2_cv - penalty * (k / p).
    pop_size : int, default=50
        Population size.
    n_gen : int, default=50
        Number of generations.
    cv : int, default=10
        Number of CV folds.
    random_state : int or None, default=None
        RNG seed for reproducibility.
    n_workers : int, default=1
        Number of threads for fitness evaluation.
    model_class : class or None, default=None
        Model class for prediction. Must follow scikit-learn API
        (fit(X, y) and predict(X) methods). If None, uses OLS with intercept.
    init_p : float, default=0.5
        Bernoulli probability of selecting each feature at initialization.
    elitism : int, default=2
        Number of best individuals (by R2pen) carried over unchanged.
    tournament_k : int, default=3
        Tournament size for selection (>=2).
    crossover_rate : float, default=0.9
        Probability of applying crossover to a pair.
    mutation_rate : float or None, default=None
        Per-gene mutation probability. If None, uses 1/p.
    max_features : int or None, default=None
        Maximum number of selected predictors (hard constraint).
    min_features : int, default=0
        Minimum number of selected predictors (hard constraint).
    early_stop_rounds : int or None, default=10
        Early stopping patience on best R2pen. None disables.
    early_stop_tol : float, default=1e-6
        Improvement tolerance for early stopping.
    return_history : bool, default=True
        If True, returns per-generation history.

    Returns
    -------
    out : dict
        Contains:
        - "selected": ndarray of shape (p,), 0/1 mask
        - "R2": float, best CV R^2 (unpenalized)
        - "R2pen": float, best penalized CV R^2

        Additional fields:
        - "n_selected", "best_gen", "history" (optional), "config"

    Examples
    --------
    Basic usage with default parameters:
    
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(200, 10))
    >>> beta = np.zeros(10); beta[[1, 4, 7]] = [2.0, -1.5, 1.0]
    >>> y = X @ beta + rng.normal(scale=1.0, size=200)
    >>> out = select(X, y, penalty=0.1, pop_size=40, n_gen=30, random_state=1)
    >>> out["selected"].shape
    (10,)
    >>> out["n_selected"]  # Number of selected features
    >>> out["R2"]  # Cross-validated R² (unpenalized)
    >>> out["R2pen"]  # Penalized R²
    
    Using custom penalty to encourage sparsity:
    
    >>> out_sparse = select(X, y, penalty=0.2, pop_size=50, n_gen=50, random_state=1)
    >>> # Higher penalty should result in fewer selected features
    >>> out_sparse["n_selected"] < out["n_selected"]
    True
    
    Using parallel processing:
    
    >>> out_parallel = select(X, y, penalty=0.1, n_workers=4, random_state=1)
    
    Using custom prediction model:
    
    >>> from sklearn.linear_model import Ridge
    >>> out_ridge = select(X, y, model_class=Ridge, penalty=0.1, random_state=1)
    
    With feature constraints (min/max features):
    
    >>> out_constrained = select(X, y, min_features=2, max_features=5, random_state=1)
    >>> assert 2 <= out_constrained["n_selected"] <= 5
    """
    Xn, yn = _check_inputs(X, y)
    n, p = Xn.shape
    if p == 0:
        raise ValueError("X must have at least one predictor column.")

    if mutation_rate is None:
        mutation_rate = 1.0 / p

    cfg = _GAConfig(
        penalty=float(penalty),
        pop_size=int(pop_size),
        n_gen=int(n_gen),
        cv=int(cv),
        random_state=random_state,
        n_workers=int(n_workers),
        model_class=model_class,
        init_p=float(init_p),
        elitism=int(elitism),
        tournament_k=int(tournament_k),
        crossover_rate=float(crossover_rate),
        mutation_rate=float(mutation_rate),
        max_features=None if max_features is None else int(max_features),
        min_features=int(min_features),
        early_stop_rounds=None if early_stop_rounds is None else int(early_stop_rounds),
        early_stop_tol=float(early_stop_tol),
    )
    _validate_config(cfg, p)

    rng = np.random.default_rng(cfg.random_state)
    folds = _make_folds(n, cfg.cv, rng)

    sst = float(np.sum((yn - float(np.mean(yn))) ** 2))
    y_is_constant = sst <= 0.0

    cache: Dict[bytes, Tuple[float, float]] = {}

    pop = _init_population(rng, cfg.pop_size, p, cfg.init_p, cfg.min_features, cfg.max_features)

    history = {"best_R2": [], "best_R2pen": [], "mean_R2pen": [], "best_k": []}

    best_mask = None
    best_R2 = -np.inf
    best_R2pen = -np.inf
    best_gen = -1
    no_improve = 0

    for gen in range(cfg.n_gen):
        R2s, R2pens = _evaluate_population(
            Xn, yn, pop, folds, sst, y_is_constant, cfg.penalty, cfg.n_workers, cfg.model_class, cache
        )

        idx_best = int(np.argmax(R2pens))
        gen_best_R2 = float(R2s[idx_best])
        gen_best_R2pen = float(R2pens[idx_best])
        gen_best_mask = pop[idx_best].copy()

        if gen_best_R2pen > best_R2pen + cfg.early_stop_tol:
            best_R2pen = gen_best_R2pen
            best_R2 = gen_best_R2
            best_mask = gen_best_mask
            best_gen = gen
            no_improve = 0
        else:
            no_improve += 1

        if return_history:
            history["best_R2"].append(gen_best_R2)
            history["best_R2pen"].append(gen_best_R2pen)
            history["mean_R2pen"].append(float(np.mean(R2pens)))
            history["best_k"].append(int(np.sum(gen_best_mask)))

        if cfg.early_stop_rounds is not None and no_improve >= cfg.early_stop_rounds:
            break

        elites = _elitism(pop, R2pens, cfg.elitism)
        parents = _tournament_select(
            rng, pop, R2pens, cfg.pop_size - elites.shape[0], cfg.tournament_k
        )
        children = _make_children(
            rng,
            parents,
            p,
            cfg.crossover_rate,
            cfg.mutation_rate,
            cfg.min_features,
            cfg.max_features,
        )
        pop = np.vstack([elites, children])

    if best_mask is None:
        best_mask = pop[0].copy()
        best_R2, best_R2pen = 0.0, 0.0

    out = {
        "selected": best_mask.astype(int),
        "R2": float(best_R2),
        "R2pen": float(best_R2pen),
        "n_selected": int(np.sum(best_mask)),
        "best_gen": int(best_gen),
        "config": {
            "penalty": cfg.penalty,
            "pop_size": cfg.pop_size,
            "n_gen": cfg.n_gen,
            "cv": cfg.cv,
            "random_state": cfg.random_state,
            "n_workers": cfg.n_workers,
            "model_class": cfg.model_class,
            "init_p": cfg.init_p,
            "elitism": cfg.elitism,
            "tournament_k": cfg.tournament_k,
            "crossover_rate": cfg.crossover_rate,
            "mutation_rate": cfg.mutation_rate,
            "max_features": cfg.max_features,
            "min_features": cfg.min_features,
            "early_stop_rounds": cfg.early_stop_rounds,
            "early_stop_tol": cfg.early_stop_tol,
        },
    }
    if return_history:
        out["history"] = history
    return out


# -----------------------------
# Validation / preprocessing
# -----------------------------


def _check_inputs(X, y) -> Tuple[np.ndarray, np.ndarray]:
    """Validate and convert input arrays X and y to proper format."""
    Xn = np.asarray(X)
    yn = np.asarray(y)

    if Xn.ndim != 2:
        raise ValueError("X must be 2D with shape (n_samples, n_features).")

    if yn.ndim == 2 and yn.shape[1] == 1:
        yn = yn[:, 0]
    if yn.ndim != 1:
        raise ValueError("y must be 1D (or 2D with a single column).")

    if Xn.shape[0] != yn.shape[0]:
        raise ValueError("X and y must have the same number of rows.")

    Xn = Xn.astype(float, copy=False)
    yn = yn.astype(float, copy=False)

    if not np.isfinite(Xn).all():
        raise ValueError("X contains NaN/Inf.")
    if not np.isfinite(yn).all():
        raise ValueError("y contains NaN/Inf.")

    return Xn, yn


def _validate_config(cfg: _GAConfig, p: int) -> None:
    """Validate GA configuration parameters."""
    if cfg.pop_size <= 0:
        raise ValueError("pop_size must be positive.")
    if cfg.n_gen < 0:
        raise ValueError("n_gen must be nonnegative.")
    if cfg.cv < 2:
        raise ValueError("cv must be >= 2.")
    if cfg.n_workers < 1:
        raise ValueError("n_workers must be >= 1.")
    if not (0.0 <= cfg.init_p <= 1.0):
        raise ValueError("init_p must be in [0, 1].")
    if cfg.elitism < 0 or cfg.elitism >= cfg.pop_size:
        raise ValueError("elitism must be >=0 and < pop_size.")
    if cfg.tournament_k < 2:
        raise ValueError("tournament_k must be >= 2.")
    if not (0.0 <= cfg.crossover_rate <= 1.0):
        raise ValueError("crossover_rate must be in [0, 1].")
    if not (0.0 <= cfg.mutation_rate <= 1.0):
        raise ValueError("mutation_rate must be in [0, 1].")
    if cfg.max_features is not None and cfg.max_features < 0:
        raise ValueError("max_features must be >= 0.")
    if cfg.max_features is not None and cfg.max_features > p:
        raise ValueError("max_features cannot exceed p.")
    if cfg.min_features < 0 or cfg.min_features > p:
        raise ValueError("min_features must be between 0 and p.")
    if cfg.max_features is not None and cfg.min_features > cfg.max_features:
        raise ValueError("min_features cannot exceed max_features.")
    if cfg.early_stop_rounds is not None and cfg.early_stop_rounds < 1:
        raise ValueError("early_stop_rounds must be >= 1 or None.")


def _make_folds(n: int, cv: int, rng: np.random.Generator) -> List[np.ndarray]:
    """Create random folds for cross-validation."""
    idx = np.arange(n)
    rng.shuffle(idx)
    return np.array_split(idx, cv)


# -----------------------------
# Population operators
# -----------------------------


def _init_population(
    rng: np.random.Generator,
    pop_size: int,
    p: int,
    init_p: float,
    min_features: int,
    max_features: Optional[int],
) -> np.ndarray:
    """Initialize population with random binary feature masks."""
    pop = rng.random((pop_size, p)) < init_p

    # Stabilizers
    if pop_size >= 1:
        pop[0] = False  # empty model
    if pop_size >= 2:
        pop[1] = True   # full model

    for i in range(pop_size):
        pop[i] = _repair_mask(rng, pop[i], min_features, max_features)

    return pop.astype(bool, copy=False)


def _elitism(pop: np.ndarray, fitness: np.ndarray, elitism: int) -> np.ndarray:
    """Select elite individuals (best by fitness) to carry over unchanged."""
    if elitism <= 0:
        return pop[:0].copy()
    elite_idx = np.argsort(fitness)[-elitism:][::-1]
    return pop[elite_idx].copy()


def _tournament_select(
    rng: np.random.Generator,
    pop: np.ndarray,
    fitness: np.ndarray,
    n_select: int,
    tournament_k: int,
) -> np.ndarray:
    """Select parents using tournament selection."""
    pop_size = pop.shape[0]
    out = np.empty((n_select, pop.shape[1]), dtype=bool)
    for i in range(n_select):
        cand = rng.integers(0, pop_size, size=tournament_k)
        winner = cand[np.argmax(fitness[cand])]
        out[i] = pop[winner]
    return out


def _make_children(
    rng: np.random.Generator,
    parents: np.ndarray,
    p: int,
    crossover_rate: float,
    mutation_rate: float,
    min_features: int,
    max_features: Optional[int],
) -> np.ndarray:
    """Create children from parents via crossover and mutation."""
    n = parents.shape[0]
    children = np.empty_like(parents)

    i = 0
    while i < n:
        if i == n - 1:
            child = parents[i].copy()
            child = _mutate(rng, child, mutation_rate)
            child = _repair_mask(rng, child, min_features, max_features)
            children[i] = child
            break

        p1 = parents[i]
        p2 = parents[i + 1]
        if rng.random() < crossover_rate:
            c1, c2 = _uniform_crossover(rng, p1, p2)
        else:
            c1, c2 = p1.copy(), p2.copy()

        c1 = _mutate(rng, c1, mutation_rate)
        c2 = _mutate(rng, c2, mutation_rate)

        c1 = _repair_mask(rng, c1, min_features, max_features)
        c2 = _repair_mask(rng, c2, min_features, max_features)

        children[i] = c1
        children[i + 1] = c2
        i += 2

    return children


def _uniform_crossover(
    rng: np.random.Generator, a: np.ndarray, b: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Perform uniform crossover between two parents."""
    mask = rng.random(a.shape[0]) < 0.5
    c1 = a.copy()
    c2 = b.copy()
    c1[mask] = b[mask]
    c2[mask] = a[mask]
    return c1, c2


def _mutate(rng: np.random.Generator, ind: np.ndarray, mutation_rate: float) -> np.ndarray:
    """Apply bit-flip mutation to an individual."""
    flips = rng.random(ind.shape[0]) < mutation_rate
    if np.any(flips):
        ind = ind.copy()
        ind[flips] = ~ind[flips]
    return ind


def _repair_mask(
    rng: np.random.Generator,
    mask: np.ndarray,
    min_features: int,
    max_features: Optional[int],
) -> np.ndarray:
    """Repair feature mask to satisfy min/max feature constraints."""
    k = int(np.sum(mask))
    out = mask.copy()

    if max_features is not None and k > max_features:
        ones = np.flatnonzero(out)
        drop = rng.choice(ones, size=(k - max_features), replace=False)
        out[drop] = False
        k = max_features

    if k < min_features:
        zeros = np.flatnonzero(~out)
        add = rng.choice(zeros, size=(min_features - k), replace=False)
        out[add] = True

    if max_features == 0:
        out[:] = False

    return out


# -----------------------------
# Fitness evaluation
# -----------------------------


def _evaluate_population(
    X: np.ndarray,
    y: np.ndarray,
    pop: np.ndarray,
    folds: List[np.ndarray],
    sst: float,
    y_is_constant: bool,
    penalty: float,
    n_workers: int,
    model_class: Optional[Type[Any]],
    cache: Dict[bytes, Tuple[float, float]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate fitness for entire population, using caching and parallelization."""
    # Collect unique masks
    uniq: Dict[bytes, np.ndarray] = {}
    for m in pop:
        k = m.tobytes()
        if k not in uniq:
            uniq[k] = m

    to_compute: List[Tuple[bytes, np.ndarray]] = [(k, m) for k, m in uniq.items() if k not in cache]

    if to_compute:
        if n_workers == 1:
            for k, m in to_compute:
                cache[k] = _fitness_for_mask(X, y, m, folds, sst, y_is_constant, penalty, model_class)
        else:
            from concurrent.futures import ThreadPoolExecutor

            def _job(item):
                kk, mm = item
                return kk, _fitness_for_mask(X, y, mm, folds, sst, y_is_constant, penalty, model_class)

            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                for kk, fit in ex.map(_job, to_compute):
                    cache[kk] = fit

    R2s = np.empty(pop.shape[0], dtype=float)
    R2pens = np.empty(pop.shape[0], dtype=float)
    for i, m in enumerate(pop):
        r2, r2p = cache[m.tobytes()]
        R2s[i] = r2
        R2pens[i] = r2p
    return R2s, R2pens


def _fitness_for_mask(
    X: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    folds: List[np.ndarray],
    sst: float,
    y_is_constant: bool,
    penalty: float,
    model_class: Optional[Type[Any]],
) -> Tuple[float, float]:
    """Compute CV R² and penalized R² for a single feature mask."""
    p = X.shape[1]
    k = int(np.sum(mask))
    frac = (k / p) if p > 0 else 0.0

    if y_is_constant:
        r2 = 1.0
        return float(r2), float(r2 - penalty * frac)

    sse = _cv_sse(X, y, mask, folds, model_class)
    if sse < 0:
        sse = 0.0
    r2 = 1.0 - (float(sse) / float(sst))
    r2pen = r2 - penalty * frac
    return float(r2), float(r2pen)


def _cv_sse(
    X: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    folds: List[np.ndarray],
    model_class: Optional[Type[Any]],
) -> float:
    """
    Compute cross-validated sum of squared errors.
    
    If model_class is None, uses OLS with intercept.
    Otherwise, uses the provided model class (must follow scikit-learn API).
    """
    n = X.shape[0]
    all_idx = np.arange(n)
    cols = np.flatnonzero(mask)

    sse = 0.0
    for test_idx in folds:
        test_idx = np.asarray(test_idx, dtype=int)
        train_mask = np.ones(n, dtype=bool)
        train_mask[test_idx] = False
        train_idx = all_idx[train_mask]

        y_train = y[train_idx]
        y_test = y[test_idx]

        if cols.size == 0:
            # No features selected: predict mean
            mu = float(np.mean(y_train))
            err = y_test - mu
            sse += float(np.dot(err, err))
            continue

        X_train = X[train_idx][:, cols]
        X_test = X[test_idx][:, cols]

        if model_class is None:
            # Use OLS with intercept
            coef, intercept = _ols_fit_intercept(X_train, y_train)
            y_pred = intercept + X_test @ coef
        else:
            # Use custom model class (must follow scikit-learn API)
            try:
                model = model_class()
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
            except Exception:
                # If model fails, return large SSE
                return float('inf')

        err = y_test - y_pred
        sse += float(np.dot(err, err))

    return float(sse)


def _ols_fit_intercept(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
    """Fit OLS regression with intercept, return coefficients and intercept."""
    n = X.shape[0]
    A = np.empty((n, X.shape[1] + 1), dtype=float)
    A[:, 0] = 1.0
    A[:, 1:] = X
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    intercept = float(beta[0])
    coef = beta[1:].astype(float, copy=False)
    return coef, intercept