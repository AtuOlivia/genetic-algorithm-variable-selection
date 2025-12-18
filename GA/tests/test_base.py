from .setdata import X_diab, y_diab
import pytest
import numpy as np
import GA
import inspect

def test_output():
    result1 = GA.select(X_diab, y_diab)  # dataframe, series as inputs
    assert isinstance(result1, dict)
    assert 'selected' in result1.keys() and 'R2' in result1.keys() and 'R2pen' in result1.keys()

    # Check that can sum `selected` to get number of predictors selected.
    assert isinstance(np.sum(result1['selected']), (np.int64, np.int32, np.float64))
    
    result2 = GA.select(X_diab, y_diab, penalty=0.1)
    assert isinstance(result2, dict)
    assert 'selected' in result2.keys() and 'R2' in result2.keys() and 'R2pen' in result2.keys()

def test_req_args():
    sig = inspect.signature(GA.select)
    assert "penalty" in sig.parameters
    assert "pop_size" in sig.parameters
    assert "n_gen" in sig.parameters

def test_bad_input():
    # Swapped arguments: X should be 2D; y should be 1D -> expect ValueError
    with pytest.raises(ValueError):
        GA.select(y_diab, X_diab)

def test_known_truth():
    """
    Test with simulated data where we know which features are important.
    Verify that the GA can correctly identify the important features.
    """
    rng = np.random.default_rng(42)
    n_samples, n_features = 200, 20
    
    # Create data with known important features: indices 2, 5, 8
    X = rng.normal(size=(n_samples, n_features))
    beta = np.zeros(n_features)
    true_features = [2, 5, 8]
    beta[true_features] = [1.5, -1.0, 0.8]
    y = X @ beta + rng.normal(scale=0.5, size=n_samples)
    
    # Run GA with reasonable parameters
    result = GA.select(X, y, penalty=0.05, pop_size=50, n_gen=30, random_state=42)
    
    selected_indices = np.where(result['selected'])[0].tolist()
    
    # Check that at least 2 out of 3 true features are selected
    # (allowing for some stochasticity in GA)
    overlap = len(set(selected_indices) & set(true_features))
    assert overlap >= 2, f"Expected at least 2 true features, got {overlap}. Selected: {selected_indices}, True: {true_features}"
    
    # Check that R² is reasonable (should be > 0.5 for this signal strength)
    assert result['R2'] > 0.5, f"R² too low: {result['R2']}, expected > 0.5"
    
    # Check that R²pen makes sense (should be <= R²)
    assert result['R2pen'] <= result['R2'], "R²pen should be <= R²"

def test_r2_range():
    """
    Test that R² values are in reasonable range [0, 1] or slightly negative
    (negative can occur in cross-validation if model is worse than mean).
    """
    rng = np.random.default_rng(123)
    X = rng.normal(size=(100, 10))
    y = rng.normal(size=100)
    
    result = GA.select(X, y, pop_size=30, n_gen=10, random_state=123)
    
    # R² should be between -infinity and 1 (allowing for negative CV R²)
    assert result['R2'] <= 1.0, f"R² should be <= 1.0, got {result['R2']}"
    
    # R²pen should also be <= 1.0
    assert result['R2pen'] <= 1.0, f"R²pen should be <= 1.0, got {result['R2pen']}"
    
    # With penalty, R²pen should be <= R²
    assert result['R2pen'] <= result['R2'], "R²pen should be <= R² when penalty >= 0"