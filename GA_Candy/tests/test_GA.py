import pytest
import numpy as np
from GA import select

def test_output_structure():
    """Check if the function returns the correct dictionary keys."""
    # Create random dummy data
    X = np.random.rand(10, 3)
    y = np.random.rand(10)
    
    # Run a quick GA (1 gen, small pop) just to check output format
    result = select(X, y, n_gen=1, pop_size=5)
    
    assert isinstance(result, dict)
    assert "best_model" in result
    assert "best_subset" in result
    assert "features_selected" in result
    assert "fitness" in result

def test_perfect_prediction():
    """
    Sanity Check: Can it find obvious features?
    If y = 5*x1, it MUST select column 0.
    """
    np.random.seed(42)
    # 50 samples, 5 features
    X = np.random.rand(50, 5)
    # Target depends ONLY on column 0
    y = 5 * X[:, 0]
    
    # Run GA with defaults
    result = select(X, y, n_gen=5, pop_size=10, verbose=False)
    
    # Check if column 0 is in the selected features
    assert 0 in result['features_selected']
    # Fitness should be perfect (close to 1.0)
    assert result['fitness'] > 0.99