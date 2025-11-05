"""import numpy as np

age = np.array([33,44,22,63,44,34,36])
city = np.array(['1', '1','4','5','5','3','2'])
x = age

from tensorflow.keras.utils import to_categorical
y = to_categorical(x)
print(y)"""

"""import numpy as np
age = np.array([33,44,22,63,44,34,36,54])
city = np.array(['San Francisco', 'San Francisco', 
                 'New York', 'Chicago','New York', 
                 'San Francisco', 'Chicago', 'Chicago'])
x = age
from tensorflow.keras.utils import to_categorical

y = (city)

from sklearn.preprocessing import LabelEncoder
label_encoder = LabelEncoder()

vector = label_encoder.fit_transform(city)

y = to_categorical(vector)
"""


from sklearn.datasets import make_blobs
from matplotlib import pyplot as plt
from numpy import where
from tensorflow.keras.utils import to_categorical
x,y = make_blobs(n_samples=1000, centers = 3 , n_features = 2, cluster_std = 2, random_state = 2)

y = to_categorical(y)


for class_value in range(3):
    row_ix = where(y == class_value)
    
    plt.scatter(x[row_ix, 0], x[row_ix,1])

plt.show()