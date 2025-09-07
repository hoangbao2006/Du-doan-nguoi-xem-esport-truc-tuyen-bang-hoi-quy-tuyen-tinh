import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,r2_score

np.random.seed(42)
years=np.arange (2010,2025)

prize_pool=np.random.randint(100,5000,len(years))
teams=np.random.randint(8,32,len(years))
days=np.random.randint(3,14,len(years))

viewer=50+0.5*prize_pool+20*teams+10*days+np.random.normal(0,100,len(years))
df=pd.DataFrame({
    "year":years,
    "prize_pool":prize_pool,
    "teams":teams,
    "days":days,
    "views":viewer
})
print ("Dataset mau")
print (df.head())

x=df[["prize_pool","teams","days"]]
y=df["views"]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(x_train,y_train)

y_pred=model.predict(x_test)

print ("\nKet qua hoi quy tuyen tinh")
print ("He so (coefficients):",model.coef_)
print ("Intercept:",model.intercept_)
print ("RMSE:",np.sqrt(mean_squared_error(y_test,y_pred)))

print ("R2 score:",r2_score(y_test,y_pred))

plt.figure(figsize=(8,5))
plt.scatter(y_test,y_pred,color="blue")
plt.plot([y_test.min(),y_test.max()],[y_test.min(),y_test.max()])

plt.xlabel("Gia tri thuc te nguoi xem")
plt.ylabel("Gia tri du doan")
plt.title ("so sanh gia tri thuc vs du doan (Linear Regression)")
plt.show()