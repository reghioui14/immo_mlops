import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_squared_error, r2_score

def main():
    model = pickle.load(open("models/model.pkl", "rb"))
    res = {}
    for s in ["train", "test"]:
        X = pd.read_csv(f"data/split/X_{s}.csv")
        y = pd.read_csv(f"data/split/y_{s}.csv")["SalePrice"]
        pred = model.predict(X)
        res[f"rmse_{s}"] = float(np.sqrt(mean_squared_error(y, pred)))
        res[f"r2_{s}"] = float(r2_score(y, pred))
    Path("reports").mkdir(exist_ok=True)
    json.dump(res, open("reports/metrics.json", "w"), indent=2)
    print(res)

if __name__ == "__main__":
    main()
