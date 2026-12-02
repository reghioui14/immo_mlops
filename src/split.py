import pandas as pd
import yaml
from pathlib import Path
from sklearn.model_selection import train_test_split

def main():
    p = yaml.safe_load(open("params.yaml"))["split"]
    df = pd.read_csv("data/processed/dataset.csv")
    y = df["SalePrice"]
    X = df.drop(columns=["SalePrice"])
    bins = pd.qcut(y, q=p["n_bins"], labels=False)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=p["test_size"], stratify=bins, random_state=p["seed"])
    out = Path("data/split")
    out.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(out / "X_train.csv", index=False)
    X_test.to_csv(out / "X_test.csv", index=False)
    y_train.to_csv(out / "y_train.csv", index=False)
    y_test.to_csv(out / "y_test.csv", index=False)

if __name__ == "__main__":
    main()