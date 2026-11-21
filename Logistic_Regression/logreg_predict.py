import pandas as pd
from logreg_train import Logistic_Regression
from load_data import load_dataset

df = load_dataset("../DATA/dataset_test.csv")
features = df.loc[:, "Arithmancy":"Flying"].drop(columns=['Defense Against the Dark Arts'])

model = Logistic_Regression().load("weights.json")
out = pd.DataFrame({"Index": range(len(df)), "Hogwarts House": model.predict(features)})
out.to_csv("houses.csv", index=False)
