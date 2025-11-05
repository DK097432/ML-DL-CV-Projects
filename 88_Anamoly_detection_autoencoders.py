import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv('anomaly.csv')

#df['Power'].plot(kind= 'hist', title = 'Power Reading', bins = 30, figsize = (12,10))
#plt.show()
# Most values are between 90 to 100 with some anomalies

# to see how the data is spread between Good and Bad
print(df.groupby('Quality')['Quality'].count())

df.drop(['Date'], axis = 1, inplace = True)
#print(df.head(3))

# Convert Non-Numeric to Numeric
df.Quality[df.Quality == 'Good'] = 1 
df.Quality[df.Quality == 'Bad'] = 2 

good_mask = df['Quality'] == 1 # all good to be True for good Data Points
bad_mask = df['Quality'] == 2 # All values False for good Data Points

df.drop('Quality', axis = 1, inplace = True) #Because we are predicting Quality so we drop it

# We put the good and bad masks in varuables df_good and df_bad
df_good = df[good_mask]
df_bad = df[bad_mask]

print(f'Good Count :{len(df_good)}')
print(f'Bad Count : {len(df_bad)}')

# Now we will make a feature vector that will go into the Nueral Network because we are using Dense Layres not Conv Layers
x_good = df_good.values
x_bad = df_bad.values

from sklearn.model_selection import train_test_split

x_good_train,x_good_test = train_test_split(x_good, test_size = 0.25, random_state = 42)

print (f'Good Train Count : {len(x_good_train)}')
print (f'Good Test Count : {len(x_good_test)}')

############################

# Defining the autoencoder Model
#Since we are dealing with numeric values we can only use Dense Values
from sklearn import metrics
import numpy as np
import pandas as pd
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential

model = Sequential()
model.add(Dense(10, input_dim = x_good.shape[1], activation = 'relu'))
model.add(Dense(3,activation = 'relu'))
model.add(Dense(10, activation = 'relu'))
model.add(Dense(x_good.shape[1]))
model.compile(loss = 'mean_squared_error', optimizer = 'adam')
model.summary()

model.fit (x_good_train,x_good_train, verbose = 1, epochs = 100)

predict = model.predict(x_good_test)
score1 = np.sqrt(metrics.mean_squared_error(predict, x_good_test))

predict = model.predict (x_good)
score2 = np.sqrt(metrics.mean_squared_error(predict, x_good))

predict = model.predict(x_bad)
score3 = np.sqrt (metrics.mean_squared_error(predict, x_bad))

print(f'Insamplw Good Score (RMSE): {score1}'.format(score1))
print(f'Out of Sample Good Score (RMSE): {score2}')
print(f'Bad Sample Score (RMSE): {score3}')