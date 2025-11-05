from tensorflow.keras.preprocessing.image import ImageDataGenerator
from skimage import io
import numpy as np

i = 0

datagen = ImageDataGenerator(
    rotation_range = 45,
    width_shift_range = 0.2,
    height_shift_range = 0.2,
    zoom_range = 0.2,
    shear_range = 0.2,
    horizontal_flip = True,
    fill_mode = 'reflect'
)

for batch in datagen.flow_from_directory(directory = 'dataset/train/',
                                         batch_size = 16,
                                         target_size = (256,256),
                                         color_mode = 'rgb',
                                         save_to_dir = 'Augmented',
                                         save_prefix = 'aug',
                                         save_format = 'png'):
    i +=1
    if i>33:
        break