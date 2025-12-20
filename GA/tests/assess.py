from setdata import X_diab, y_diab
import GA
import time
import numpy as np

## Diabetes example

print("Performance on diabetes dataset. This set of best covariates is based on an exhaustive all subsets search using AIC as the fitness score (rather than CV-based prediction error), with the R^2 simply the in-sample R^2 (and therefore likely a bit too high) based on that set of predictors. Your predictor set might differ a bit and your CV R^2 might be a bit lower. For this task, if your time reaches into the 10s or 100s of seconds (when using a simple method like regression), that would be concerning.\n")

print(f"AIC-based best predictors (0-based indexing): 1,2,3,4,5,8 (sex+bmi+bp+s1+s2+s5)") 
print(f"In-sample R^2: 0.515")

# Use a fixed random seed for reproducibility
RANDOM_STATE = 42

print("\n" + "="*60)
print("Basic Run (default parameters)")
print("="*60)
t0 = time.time()
results = GA.select(X_diab, y_diab, random_state=RANDOM_STATE)
fulltime = time.time() - t0

print(f"Selected predictors {results['selected']}.")
print(f"Number of predictors {np.sum(results['selected'])}.")
print(f"CV R2: {results['R2']:.4f}.")
print(f"Penalized R2: {results['R2pen']:.4f}.")
print(f"Time taken: {fulltime:.2f}s.")

print("\n" + "="*60)
print("Parallel Speedup Comparison")
print("="*60)
print("Comparing single-threaded vs multi-threaded execution")
print("(Note: Speedup may vary depending on dataset size and system)")

# Single-threaded
t0 = time.time()
res_single = GA.select(X_diab, y_diab, n_workers=1, random_state=RANDOM_STATE, pop_size=30, n_gen=20)
time_single = time.time() - t0

# Multi-threaded (4 workers)
t1 = time.time()
res_multi = GA.select(X_diab, y_diab, n_workers=4, random_state=RANDOM_STATE, pop_size=30, n_gen=20)
time_multi = time.time() - t1

print(f"Single-worker time: {time_single:.2f}s")
print(f"Multi-worker (4) time: {time_multi:.2f}s")
if time_multi > 0:
    speedup = time_single / time_multi
    print(f"Speedup: {speedup:.2f}x")
else:
    print("Speedup: N/A (multi-worker time too small)")

print("\n" + "="*60)
print("Penalty Effect Comparison")
print("="*60)
print("Demonstrating how penalty parameter affects feature sparsity")
print("(All runs use the same random_state for fair comparison)")

for p in [0, 0.1, 0.5]:
    res = GA.select(X_diab, y_diab, penalty=p, random_state=RANDOM_STATE, pop_size=30, n_gen=20)
    k = np.sum(res['selected'])
    print(f"Penalty {p:4.1f}: {k:2d} features selected, R²_cv = {res['R2']:.4f}, R²pen = {res['R2pen']:.4f}")

print("\n" + "="*60)
