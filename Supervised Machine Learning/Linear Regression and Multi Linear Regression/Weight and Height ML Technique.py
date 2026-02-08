import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df=pd.read_csv(r"C:\Users\singh\Documents\Data Science Projects\Practice\ML Projects\Linear Regression and Multi Linear Regression\height-weight.csv")

## scatter plot
plt.scatter(df.Height,df.Weight)
plt.xlabel("Height")
plt.ylabel("Weight")
plt.title("Height vs Weight")

print(df.corr())

## seaborn for visualization
import seaborn as sns
sns.pairplot(df)
print(plt.show())

## Independent and dependent features
X=df[['Height']] ## Independent feature should be in dataframe format or 2D array
y=df['Weight']

## Train Test Split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

## Standardization
from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)
print(X_train)
print(X_test)

#Linear Regression Model
from sklearn.linear_model import LinearRegression
regression=LinearRegression(n_jobs=-1)
regression.fit(X_train,y_train)
print("Coefficient or slope:", regression.coef_)
print("Intercept:", regression.intercept_)

## plot Training dat plot best fit line
plt.scatter(X_train, y_train, color='blue')
plt.plot(X_train, regression.predict(X_train), color='red')
plt.xlabel("Height")
plt.ylabel("Weight")
plt.title("Height vs Weight (Training Data)")
print(plt.show())

## Predictions
y_pred=regression.predict(X_test)

## performance metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
mse=mean_squared_error(y_test,y_pred)
mae=mean_absolute_error(y_test,y_pred)
rmse=np.sqrt(mse)
r2=r2_score(y_test,y_pred)
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("R2 Score:", r2)

## OLS Method using statsmodels
import statsmodels.api as sm
model=sm.OLS(y_train, sm.add_constant(X_train)).fit()
predictions=model.predict(sm.add_constant(X_test))
print(predictions)
print(model.summary())

##Predict weight for a given height
print("Predicted weight for height 170 cm:", regression.predict(scaler.transform([[170]])))