from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier()

X=[
    [7,2], #apple
    [8,3], #apple
    [9,8], #orange
    [10,9] #orange
]

y=[0,0,1,1]
model.fit(X,y)
size=float(input("enter the furit size"))
shade= float(input("enter the color shade: "))
result =model.predict([[size,shade]])[0]

if result == 0:
    print("this is likely an apple")
else:
    print("it can be a orange")