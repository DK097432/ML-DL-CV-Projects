from matplotlib.pyplot import imshow, show
import numpy as np
import cv2
from keras.preprocessing.image import img_to_array
from tensorflow.keras.layers import Conv2D, MaxPooling2D, UpSampling2D
from tensorflow.keras.models import Sequential
import os

SIZE = 256

img_data = []
path1 = 'einstein_monalisa/einstein/'
files = os.listdir(path1)
for i in files:
    img = cv2.imread(path1 + '/' + i,1)
    img = cv2.resize(img, (SIZE,SIZE))
    img_data.append(img_to_array(img))
    

img_data2 = []
path2 = 'einstein_monalisa/monalisa/'
files = os.listdir(path2)
for i in files:
    img = cv2.imread(path2 + '/' + i, 1)
    img = cv2.resize(img, (SIZE, SIZE))
    img_data2.append(img_to_array(img))
    

img_array = np.reshape(img_data, (len(img_data),SIZE, SIZE,3))
img_array = img_array.astype('float32') / 255.

img_array2 = np.reshape(img_data2,(len(img_data2),SIZE, SIZE,3))
img_array2 = img_array2.astype('float32') / 255. # Normalizing 


# Original Einstein image for prediction of monalisa
img_data3 = []

img3 = cv2.imread('einstein_original.jpg', 1)
img3 = cv2.cvtColor(img3, cv2.COLOR_BGR2RGB)
img3 = cv2.resize(img3, (SIZE,SIZE))
img_data3.append(img_to_array(img3))

img_array3 = np.reshape(img_data3, (len(img_data3), SIZE,SIZE,3))
img_array3 = img_array3.astype('float32') / 255. # Normalizing

import time
start = time.time()

model = Sequential()
model.add(Conv2D(32, (3,3), activation = 'relu', padding = 'same', input_shape = (SIZE, SIZE, 3)))
model.add(MaxPooling2D((2,2), padding = 'same'))
model.add(Conv2D(8, (3,3), activation = 'relu', padding = 'same'))
model.add(MaxPooling2D((2,2), padding = 'same'))
model.add(Conv2D(8, (3,3), activation = 'relu', padding = 'same'))

model.add(MaxPooling2D((2,2), padding = 'same'))

model.add(Conv2D(8, (3,3), activation = 'relu', padding = 'same'))
model.add(UpSampling2D((2,2)))
model.add(Conv2D(8, (3,3), activation = 'relu', padding = 'same'))
model.add(UpSampling2D((2,2)))
model.add(Conv2D(32, (3,3), activation = 'relu', padding = 'same'))
model.add(UpSampling2D((2,2)))
model.add(Conv2D(3, (3,3), activation = 'relu', padding = 'same'))

model.compile(optimizer = 'adam', loss = 'mean_squared_error', metrics = ['accuracy'])
model.summary()

import tensorflow as tf

#callbacks = [tf.keras.callbacks.TensorBoard(log_dir = 'einstein_monalisa/einstein/')]

model.fit(img_array, img_array2, epochs = 1000, shuffle = True)

finish = time.time()

print ("total Time  = ", finish-start)

model.save('89b_einstein_autoencoder.model')

print("output")
predict = model.predict(img_array3)

imshow(predict[0].reshape(SIZE,SIZE,3))
show()