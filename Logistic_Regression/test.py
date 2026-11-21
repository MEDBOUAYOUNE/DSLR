from logreg_train import Logistic_Regression
from load_data import load_dataset

df =  load_dataset("../DATA/dataset_train.csv")

# Note:  drop Flying feautre ig Too
feauters = df.loc[:, "Arithmancy":"Flying"].drop(columns=['Defense Against the Dark Arts'])
target = df['Hogwarts House']


loR = Logistic_Regression()
loR.fit(feauters, target)
