import tensorflow as tf
from keras.models import Sequential
from keras.layers import Conv2D, UpSampling2D
import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
from skimage.color import rgb2lab, lab2rgb
from skimage.io import imsave
import cv2
from skimage.transform import resize
import matplotlib.pyplot as plt

# load the saved model and test it on images

model = tf.saved_model.load('colorize_encoder.h5')

img1_color = []

img1 = img_to_array(load_img('drive/MyDrive/90_dataset/A/1.pexels-photo-1172064.jpeg'))
img1 = resize(img1, (256,256))
img1_color.append(img1)

img1_color = np.array(img1_color, dtype = float)
img1_color = rgb2lab(1.0 / 255 * img1_color)[:,:,:,0]
img1_color = img1_color.reshape(img1_color.shape+(1,))

output = model.predict(img1_color)
output =  output*128

result = np.zeros((256,256,3))
result[:,:,0] = img1_color[0][:,:,0]
result[:,:,1] = output[0]

plt.imshow(lab2rgb(result))
imsave('reult.png', lab2rgb(result))


