from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
from skimage import io
import os
from PIL import Image

datagen = ImageDataGenerator(rotation_range = 45,
                             width_shift_range = 0.2,
                             height_shift_range = 0.2,
                             shear_range = 0.2,
                             zoom_range = 0.2,
                             horizontal_flip = True,
                             fill_mode = 'reflect')

image_directory = 'Test Folder/'
SIZE = 128
dataset = []

my_images = os.listdir(image_directory)

for i, image_name in enumerate(my_images):
    if(image_name.split('.')[1] == 'jpg'):
        image = io.imread(image_directory + image_name)
        image = Image.fromarray(image, 'RGB')
        image = image.resize((SIZE,SIZE))
        dataset.append(np.array(image))

img = np.array(dataset)

i = 0
for batch in datagen.flow(img,
                          batch_size = 15,
                          save_to_dir = 'Augmented',
                          save_prefix = 'aug',
                          save_format = 'jpg'):
    i += 1 
    if i>33:
        break
    