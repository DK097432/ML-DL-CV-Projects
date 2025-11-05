from keras.models import load_model
from numpy import asarray
from matplotlib import pyplot as plt
from numpy.random import randn
from tensorflow.keras.preprocessing.image import ImageDataGenerator, array_to_img, img_to_array, load_img

model = load_model('malaria_augmented_model.h5')

img1 = load_img('cell_images/1.png')
img2 = load_img('cell_images/2.png')

x1 = img_to_array(img1)
x2 = img_to_array(img2)

x1 = x1.reshape((1,) + x1.shape)
x2 = x2.reshape((1,) + x2.shape)

#x1 = model.predict(x1)
x2 = model.predict(x2)

#print('Prediction for Parasitized is : ', x1 ," where 0 indicates parsitized and 1 indicates uninfected")
print('Prediction for Uninfected is : ', x2, " where 0 indicated parasitized and 1 indicates uninfected")