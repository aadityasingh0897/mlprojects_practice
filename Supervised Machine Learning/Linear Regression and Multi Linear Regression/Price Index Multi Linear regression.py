import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

df=pd.read_csv(r"C:\Users\singh\Documents\Data Science Projects\Practice\ML Projects\Linear Regression and Multi Linear Regression\economic_index.csv")

# Drop unnecessary columns
df.drop(['month'], axis=1, inplace=True)
df.drop(['year'], axis=1, inplace=True)
df.drop(['Unnamed: 0'], axis=1, inplace=True)

## Check for missing values
print(df.isnull().sum())

## Let do some visualizations
sns.pairplot(df)
plt.show()

print(df.corr())

## Visualizing the datapoints more closely
plt.scatter(df['interest_rate'], df['unemployment_rate'],color='r')
plt.xlabel('Interest Rate')
plt.ylabel('Unemployment Rate')
plt.show()

##independent and dependent features
X = df[['interest_rate', 'unemployment_rate']] ##other code to perfom this X=df_index.iloc[:,:-1]
y = df['index_price'] ##other code to perfom this X=df_index.iloc[:,-1]
print(X)
print(y)

#train test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

sns.regplot(x=df['interest_rate'], y=df['index_price'])
plt.show()
sns.regplot(x=df['interest_rate'], y=df['unemployment_rate'])
plt.show()

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

from sklearn.linear_model import LinearRegression
regression = LinearRegression()

regression.fit(X_train, y_train)

from sklearn.model_selection import cross_val_score
cross_val_score(regression, X_train, y_train,scoring='neg_mean_squared_error', cv=3)

##predicting the values
y_pred = regression.predict(X_test)
print(y_pred)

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

## Asumptions 
plt.scatter(y_test, y_pred)
plt.show()

import statsmodels.api as sm
model=sm.OLS(y_train, sm.add_constant(X_train)).fit()
predictions=model.predict(sm.add_constant(X_test))
print(predictions)
print(model.summary())

print("Coefficient or slope:", regression.coef_)
print("Intercept:", regression.intercept_)

