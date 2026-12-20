from sklearn.preprocessing import LabelEncoder
import pandas as pd

df=pd.read_csv("sample_data.csv",encoding="utf-8")
# print(df.columns.tolist())
# print(df.head())
df.columns = df.columns.str.strip()
df_label = df.copy()

le=LabelEncoder()
df_label["Gender_Encoded"]= le.fit_transform(df_label["Gender"])
df_label["Passed_Encoded"]= le.fit_transform(df_label["Passed"])

# print("Label encoded data")
# print(df_label[["Name","Gender","Gender_Encoded","Passed","Passed_Encoded"]])

df_encoded=pd.get_dummies(df,columns=["City"],dtype=int)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.width", None)

# print(df_label)
print(df_encoded)