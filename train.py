


import pandas as pd
import pickle
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression
df = pd.read_csv("startup.csv")

df_encoded = pd.get_dummies(df,columns=["State"], drop_first =True)

x = df_encoded.drop("Profit" ,axis=1)
y = df_encoded["Profit"]

model = LinearRegression()

x_train , x_test , y_train , y_test = train_test_split(x,y,test_size=0.2 , random_state= 42)

model.fit(x_train , y_train)
r2_score = model.score(x_test , y_test)
print("R2 score for startup dataset" , r2_score)

with open("model.pkl" , "wb") as f:
    pickle.dump(model , f)
with open("features.pkl","wb") as f:
    pickle.dump(x.columns.tolist(), f)

print("model & features saved successfully")


