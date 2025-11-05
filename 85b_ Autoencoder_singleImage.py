from matplotlib import pyplot as plt
import numpy as np
import cv2
from keras.preprocessing.image import img_to_array
from tensorflow.keras.layers import Conv2D, MaxPooling2D, UpSampling2D
from tensorflow.keras.models import Sequential

np.random.seed(42)

SIZE = 256
img_data = []

img = cv2.imread('monalisa.jpg', 1)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_data.append(img_to_array(img))

img_array = np.reshape(img_data, (len(img_data),SIZE,SIZE,3))
img_array = img_array.astype('float32') / 255.

model = Sequential()
# Code/ Shrinking
model.add(Conv2D(32, (3,3), activation = 'relu', padding = 'same', input_shape = (SIZE,SIZE,3)))
model.add(MaxPooling2D((2,2), padding = 'same'))
model.add(Conv2D(8, (3,3), activation = 'relu', padding = 'same'))
model.add(MaxPooling2D((2,2), padding = 'same'))
model.add(Conv2D(8, (3,3), activation = 'relu', padding = 'same'))

model.add(MaxPooling2D((2,2), padding = 'same'))

# Decode/ Expanding

model.add(Conv2D(8, (3,3), activation = 'relu', padding = 'same'))
model.add(UpSampling2D((2,2)))
model.add(Conv2D(8, (3,3), activation = 'relu', padding = 'same'))
model.add(UpSampling2D((2,2)))
model.add(Conv2D(32, (3,3), activation = 'relu', padding = 'same'))
model.add(UpSampling2D((2,2)))
model.add(Conv2D(3, (3,3), activation = 'relu', padding = 'same'))

model.compile(optimizer = 'adam', loss = 'mean_squared_error', metrics = ['accuracy'])
model.summary()

model.fit(img_array, img_array, epochs=800, shuffle = True)

predicted = model.predict(img_array)
predicted = predicted[0].reshape(SIZE, SIZE,3)
plt.imsave('predicted_image.jpeg',predicted)