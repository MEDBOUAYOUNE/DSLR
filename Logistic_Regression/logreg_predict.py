import sys
import pandas as pd
from logreg_train import Logistic_Regression
from Helpers.load_dataset import load_dataset


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "../DATA/dataset_train.csv"
    try:
        df = load_dataset("../DATA/dataset_test.csv")
        features = df.loc[:, "Arithmancy":"Flying"].drop(columns=['Defense Against the Dark Arts'])

        model = Logistic_Regression().load("weights.json")
        target = model.predict(features)
        out = pd.DataFrame({"Index": range(len(df)), "Hogwarts House": target})
        out.to_csv("../DATA/houses.csv", index=False)
        print(model.accuracy(features, target))
        print(model.precision(features, target))

    except Exception as e:
        print(f"Error : {e}")
