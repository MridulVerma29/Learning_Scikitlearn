from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import pandas as pd

data={
    'StudyHours':[1,2,3,4,5],
    'TestScores':[40,50,60,70,80]
}
df=pd.DataFrame(data)

scalar=StandardScaler()
StandardScaled= scalar.fit_transform(df)
print(pd.DataFrame(StandardScaled,columns=['StudyHours','TestScores']))

min_scaler= MinMaxScaler()
min_scaled= min_scaler.fit_transform(df)
print("\n")
print(pd.DataFrame(min_scaled, columns=['StudyHours','TestScores']))

X=df[['StudyHours']]
y=df[['TestScores']]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2, random_state=42)
print("Testing Data")

print(X_train)