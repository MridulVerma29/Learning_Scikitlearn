from sklearn.linear_model import LinearRegression

X=[[1],[2],[3],[4],[5]]
y=[56,43,60,78,85]


model = LinearRegression()
model.fit(X,y)

hours=float(input("enter the hours you studied "))

predicted_marks=model.predict([[hours]])
print(f"Based on your {hours} studied, you may score about {predicted_marks}")
