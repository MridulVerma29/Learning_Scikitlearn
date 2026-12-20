from sklearn.linear_model import LogisticRegression

X=[[1],[2],[3],[4],[5]] 
y=[0,0,0,1,1] #fail if study<=3

model=LogisticRegression()
model.fit(X,y)
hours=float(input("enter the hours "))
result = model.predict([[hours]])[0]

if result == 1:
    print(f"Based on your {hours} hours, you are likely to pass the exam.")
else:
    print(f"Based on your {hours} hours, you are likely to fail in the exam.")    