import pandas as pd
from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestClassifier
import joblib


url= "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"

df=pd.read_csv(url)

print("✅ Columns:", df.columns.tolist()) 
x = df[["Pregnancies", "Glucose", "BloodPressure", "BMI", "Age"]]
y = df["Outcome"]

print("X:",x,"Y:",y)

X_train, X_test,y_train,y_test=train_test_split(x, y, test_size=0.2, random_state=42)

print("Xtrain",X_train,"XTest" ,X_test,"Ytrain",y_train,"yTest",y_test)

model=RandomForestClassifier()

model.fit(X_train,y_train)
joblib.dump(model, "diabetes_model.pkl")
print("✅ Model saved as diabetes_model.pkl")