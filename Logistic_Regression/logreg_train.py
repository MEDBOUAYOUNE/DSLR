import sys
from log_reg import Logistic_Regression
from load_data import load_dataset

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "../DATA/dataset_train.csv"

    try:
        df = load_dataset(path)
        target = df['Hogwarts House']
        features = df.loc[:, "Arithmancy":"Flying"].drop(columns=['Defense Against the Dark Arts'])

        model = Logistic_Regression(gd_algo="mbgd")
        model.fit(features, target)
        model.save("weights.json")
    
    except Exception as e:
        print(f"Error : {e}")

