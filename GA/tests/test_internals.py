import numpy as np
import pytest
from GA import GA

# ----------------------------------------------------------------
# 1. Configuration & Validation Logic Tests
# ----------------------------------------------------------------

def test_validate_config_errors():
    """Test if configuration validation correctly catches invalid parameters."""
    # Baseline valid configuration
    base_cfg = GA._GAConfig(
        penalty=0.0, pop_size=10, n_gen=5, cv=5, random_state=None,
        n_workers=1, init_p=0.5, elitism=1, tournament_k=3,
        crossover_rate=0.9, mutation_rate=0.01, max_features=None,
        min_features=0, early_stop_rounds=None, early_stop_tol=1e-6,
        model_class=None
    )
    p = 10  # Assume 10 features

    # Test 1: Invalid pop_size
    # Since the dataclass is frozen, we usually test _validate_config directly.
    # Because _validate_config takes a cfg object, we construct a mock or use replace.
    
    from dataclasses import replace
    
    # pop_size <= 0
    with pytest.raises(ValueError, match="pop_size"):
        GA._validate_config(replace(base_cfg, pop_size=0), p)

    # min_features > max_features
    with pytest.raises(ValueError, match="min_features cannot exceed"):
        GA._validate_config(replace(base_cfg, min_features=5, max_features=3), p)
        
    # max_features > p (total number of features)
    with pytest.raises(ValueError, match="max_features cannot exceed p"):
        GA._validate_config(replace(base_cfg, max_features=15), p)

# ----------------------------------------------------------------
# 2. Core Operators Logic Tests
# ----------------------------------------------------------------

def test_repair_mask_logic():
    """
    Test if _repair_mask strictly adheres to min_features and max_features constraints.
    This is critical for GA convergence.
    """
    rng = np.random.default_rng(42)
    
    # Scene 1: Too few features selected; must pad/fill.
    # Initial mask is all False (0 features), require minimum 3.
    mask_empty = np.zeros(10, dtype=bool)
    repaired_1 = GA._repair_mask(rng, mask_empty, min_features=3, max_features=None)
    assert np.sum(repaired_1) == 3, "Failed to satisfy min_features constraint"
    
    # Scene 2: Too many features selected; must prune.
    # Initial mask is all True (10 features), require maximum 5.
    mask_full = np.ones(10, dtype=bool)
    repaired_2 = GA._repair_mask(rng, mask_full, min_features=0, max_features=5)
    assert np.sum(repaired_2) == 5, "Failed to satisfy max_features constraint"
    
    # Scene 3: Within range; should remain unchanged.
    mask_ok = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=bool) # 3 features
    repaired_3 = GA._repair_mask(rng, mask_ok, min_features=2, max_features=5)
    np.testing.assert_array_equal(mask_ok, repaired_3, "Mask shouldn't change if constraints met")

def test_mutation_deterministic():
    """Test mutation logic: when mutation rate is 1.0, all bits should flip."""
    rng = np.random.default_rng(42)
    ind = np.zeros(10, dtype=bool) # All False
    
    # Force 100% mutation rate
    mutated = GA._mutate(rng, ind, mutation_rate=1.0)
    
    # Should all become True
    assert np.all(mutated), "Mutation rate 1.0 should flip all bits"
    assert ind.dtype == mutated.dtype

# ----------------------------------------------------------------
# 3. Math & Regression Unit Tests
# ----------------------------------------------------------------

def test_ols_fit_intercept_correctness():
    """
    Directly test the underlying _ols_fit_intercept function.
    Verify: y = 2*x1 + 3*x2 + 5 (intercept)
    """
    X = np.array([
        [1, 1],
        [1, 2],
        [2, 2],
        [2, 3]
    ], dtype=float)
    # y = 2*col0 + 3*col1 + 5
    # row0: 2*1 + 3*1 + 5 = 10
    # row1: 2*1 + 3*2 + 5 = 13
    # row2: 2*2 + 3*2 + 5 = 15
    # row3: 2*2 + 3*3 + 5 = 18
    y = np.array([10, 13, 15, 18], dtype=float)
    
    coef, intercept = GA._ols_fit_intercept(X, y)
    
    assert np.isclose(intercept, 5.0)
    assert np.allclose(coef, [2.0, 3.0])

def test_cv_sse_manual_check():
    """
    Manually verify SSE (Sum of Squared Errors) calculation logic.
    """
    # Construct minimal data: 4 samples, 2 features
    X = np.array([[1], [2], [3], [4]], dtype=float)
    y = np.array([2, 4, 6, 8], dtype=float) # y = 2x, perfect linearity
    
    # Construct a mask selecting the 0th feature
    mask = np.array([True])
    
    # Construct fold: first 2 for training, last 2 for testing (fold[0] contains test indices)
    # Note: _cv_sse accepts a list of folds, where each element is test_idx
    folds = [np.array([2, 3])] # Test on index 2,3 (values: X=3,4; y=6,8)
    
    # Call the function under test
    sse = GA._cv_sse(X, y, mask, folds, model_class=None)
    
    # Expected:
    # Train: (1,2), (2,4) -> Model: y = 2x + 0
    # Test: (3,6), (4,8) -> Pred: 6, 8 -> Error: 0
    assert sse == 0.0, "Perfect linear data should yield 0 SSE"
    
    # Construct a case with errors
    y_noisy = np.array([2, 4, 6.5, 8.5]) # Test set shifted by 0.5
    sse_noisy = GA._cv_sse(X, y_noisy, mask, folds, model_class=None)
    
    # Test errors: (6.5 - 6)^2 + (8.5 - 8)^2 = 0.25 + 0.25 = 0.5
    assert np.isclose(sse_noisy, 0.5)