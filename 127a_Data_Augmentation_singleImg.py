from tensorflow.keras.preprocessing.image import ImageDataGenerator
from skimage import io

datagen = ImageDataGenerator(
    rotation_range=45,
    width_shift_range = 0.2,
    height_shift_range = 0.2,
    shear_range = 0.2,
    zoom_range = 0.2,
    horizontal_flip = True,
    fill_mode = 'reflect'
)

img = io.imread('einstein_original.jpg')#Array with shape (256, 256, 3)

# Reshape the input image because ...
#img: Input data to datagen.flow must be Numpy array of rank 4 or a tuple.
#First element represents the number of images
img = img.reshape((1,) + img.shape)  #Array with shape (1, 256, 256, 3)

i=0
for batch in datagen.flow(img,
                          batch_size = 16,
                          save_to_dir = 'Augmented',
                          save_prefix = 'aug',
                          save_format = 'png'):
    i +=1
    if i>24:
        break
