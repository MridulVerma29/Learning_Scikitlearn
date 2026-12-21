from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

data=pd.read_csv("Student_performance_data _.csv",encoding="utf-8")

model=LinearRegression()
X=data[['StudyTimeWeekly']]
y=data['GPA']

model.fit(X,y)
predicted_scores= model.predict(X)

mae=mean_absolute_error(y,predicted_scores)
mse=mean_squared_error(y,predicted_scores)
rmse=np.sqrt(mse)
r2=r2_score(y,predicted_scores)

print("Mean absolute error: ",round(mae,2))
print("Mean squared error: ",round(mse,2))
print("Mean absolute error: ",round(rmse,2))
print("R^2 score (Model Accuracy): ",round(r2,4))

# histogram
plt.figure(figsize=(10,6))
plt.hist(data["GPA"], bins=30, color="skyblue", edgecolor='black')
plt.title("Distribution of final exam score")
plt.xlabel("Final Exam Score")
plt.ylabel("Number of students")
plt.grid(True)
plt.show()

# scatter and regression
plt.figure(figsize=(10,6))
plt.scatter(X,y, color="skyblue", label='Actual Score')
plt.plot(X,predicted_scores,color="red",label="Predicted Score(Regression Line)")
plt.title("Model Prediction Vs Actual Score")
plt.xlabel("Study Hours per week")
plt.ylabel("Final Output")
plt.grid(True)
plt.show()

new_hour=30
predicted_new_score=model.predict([[new_hour]])

print(f"Predicted final score for {new_hour} hours is {predicted_new_score} GPA")