from sklearn.neighbors import KNeighborsClassifier

model=KNeighborsClassifier(n_neighbors=3)

# fruit data
X=[
    #[weight,length]
    [180,7],
    [200,7.5],
    [250,8],
    [300,8.5],
    [330,9],
    [360,9.5]
]

# 0-->apple , 1-->orange
y=[0,0,0,1,1,1]
model.fit(X,y)

weight=float(input("enter the weight of fruit in grams: "))
height=float(input("enter the height of fruit in cm: "))

predict_neighbour=model.predict([[weight,height]])[0]

if predict_neighbour==0:
    print("this is an apple")
else:
    print("this is an orange")