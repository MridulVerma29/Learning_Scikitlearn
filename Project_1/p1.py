import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,mean_absolute_error

data=pd.read_csv("Project_1/student.csv")

X=data[['Hours']]
y=data[['Score']]

model=LinearRegression()
model.fit(X,y)

predicted_score=model.predict(X)

mae=mean_absolute_error(y,predicted_score)
mse=mean_squared_error(y,predicted_score)
rmse=np.sqrt(mse)

print("Mean Absolute Error: ",mae)
print("Mean squared Error: ",mse)
print("Root mean squared error: ",rmse)

new_prediction=float(input("enter the value: "))
new_pred=model.predict([[new_prediction]])[0][0]
print(f"Prediction for {new_prediction} hours is ",new_pred)