import numpy as np
import pandas as pd
import yaml
from pathlib import Path

def process(df, threshold):
    df_num = df.select_dtypes(include=[np.number]).dropna()
    df_num = df_num.drop(columns=["Id"])
    corr = df_num.corr()["SalePrice"].abs()
    keep = corr[corr > threshold].index.tolist()
    if "SalePrice" not in keep:
        keep.append("SalePrice")
    return df_num[keep]

def main():
    params = yaml.safe_load(open("params.yaml"))
    df = pd.read_csv("data/raw/data.csv")
    out = process(df, params["process"]["corr_threshold"])
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    out.to_csv("data/processed/dataset.csv", index=False)
    print("Dataset :", out.shape)

if __name__ == "__main__":
    main()
