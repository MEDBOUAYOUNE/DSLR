from logreg_train import Logistic_Regression
from load_data import load_dataset

df = load_dataset("../DATA/dataset_train.csv")
df = df.dropna(subset=["Hogwarts House"])

features = df.loc[:, "Arithmancy":"Flying"].drop(columns=['Defense Against the Dark Arts'])
target = df['Hogwarts House']

model = Logistic_Regression()
model.fit(features, target)
model.save("weights.json")

loaded = Logistic_Regression().load("weights.json")
print("accuracy:", (loaded.predict(features) == target.values).mean())
