import pickle
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression

def main():
    X = pd.read_csv("data/split/X_train.csv")
    y = pd.read_csv("data/split/y_train.csv")["SalePrice"]
    model = LinearRegression().fit(X, y)
    Path("models").mkdir(exist_ok=True)
    with open("models/model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("Modèle sauvegardé")

if __name__ == "__main__":
    main()