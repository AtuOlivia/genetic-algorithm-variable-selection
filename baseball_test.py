import time
import numpy as np
import pandas as pd
import GA

def main():

    path = "./baseball.dat"  

    df = pd.read_csv(path, sep=r"\s+", engine="python")

    y = df["salary"].to_numpy(dtype=float)
    X = df.drop(columns=["salary"]).to_numpy(dtype=float)
    feature_names = df.drop(columns=["salary"]).columns.to_list()

    print(f"Loaded baseball: n={X.shape[0]}, p={X.shape[1]}")
    print("Features:", feature_names)

    t0 = time.time()
    res = GA.select(
        X, y,
        penalty=0.05,   
        pop_size=60,
        n_gen=60,
        random_state=0,    
        n_workers=1        
    )
    dt = time.time() - t0

    selected_mask = res["selected"].astype(int)
    idx = np.flatnonzero(selected_mask == 1)
    selected_names = [feature_names[i] for i in idx]

    print("\n=== GA Results (baseball) ===")
    print("Selected mask:", selected_mask)
    print("Selected indices (0-based):", idx.tolist())
    print("Selected names:", selected_names)
    print("# selected:", int(np.sum(selected_mask)))
    print("CV R2:", res["R2"])
    print("Penalized CV R2 (R2pen):", res["R2pen"])
    print("Time (sec):", dt)

if __name__ == "__main__":
    main()