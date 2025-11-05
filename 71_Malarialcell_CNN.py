import numpy as np
np.random.seed(1000) # to get the same results

import cv2
import os
from PIL import Image # for resizing etc
import keras
import matplotlib.pyplot as plt

os.environ['KERAS_BACKEND'] = 'tensorflow'

image_directory = 'cell_images/'
SIZE = 150
dataset = []
label = [] # For saving labels 1 for uninfected & 0 for parasitized

parasitized_images = os.listdir(image_directory + 'Parasitized/')
for i , image_name in enumerate(parasitized_images):
    if(image_name.split('.')[1] == 'png'):
        image = cv2.imread(image_directory + 'Parasitized/' + image_name)
        iamge = Image.fromarray(image,'RGB') # Converting into array for resizing
        iamge = image.resize((SIZE,SIZE)) # Resizing the image
        dataset.append(np.array(image))  # appending the resized images into Dataframe
        label.append(0) # for parasitized images

uninfected_images = os.listdir(image_directory + 'Uninfected/')
for i , image_name in enumerate (uninfected_images):
    if (image_name.split('.')[1] == 'png'): #if image is png then proceed
        image = cv2.imread (image_directory + 'Uninfected/' +image_name)
        image = Image.fromarray(image,'RGB')
        image = image.resize ((SIZE,SIZE))
        dataset.append(np.array(image))
        label.append(1)
        
##########################################################

INPUT_SHAPE = (SIZE,SIZE,3)
inp = keras.layers.Input(shape = INPUT_SHAPE)

conv1 = keras.layers.Conv2D(32, kernel_size = (3,3), activation = 'relu', padding = 'same')(inp)

pool1 = keras.layers.MaxPooling2D(pool_size = (2,2))(conv1)
norm1 = keras.layers.BatchNormalization(axis = -1)(pool1)
drop1 = keras.layers.Dropout(rate = 0.2)(norm1)

conv2 = keras.layers.Conv2D(32, kernel_size = (3,3), activation = 'relu', padding = 'same')(drop1)

pool2 = keras.layers.MaxPooling2D(pool_size = (2,2))(conv1)
norm2 = keras.layers.BatchNormalization(axis = -1)(pool2)
drop2 = keras.layers.Dropout(rate = 0.2)(norm2)

flat = keras.layers.Flatten()(drop2) # Flatten the matrix to get it ready for dense layers

hidden1 = keras.layers.Dense(512, activation = 'relu')(flat)
norm3 = keras.layers.BatchNormalization(axis = -1)(hidden1)
drop3 = keras.layers.Dropout(rate = 0.2)(norm3)

hidden2 = keras.layers.Dense(512, activation = 'relu')(drop3)
norm4 = keras.layers.BatchNormalization(axis = -1)(hidden2)
drop4 = keras.layers.Dropout(rate = 0.2)(norm4)

out = keras.layers.Dense(2, activation = 'sigmoid')(drop4) # units=1 gives error

model = keras.Model(inputs = inp, outputs = out)
model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics=['accuracy']) # There is also binary_crossentropy

#print(model.summary())

#########################################################
# Split the Data
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical

X_train,X_test, Y_train , Y_test  = train_test_split(dataset, to_categorical(np.array(label)), test_size = 0.20, random_state = 0)

# Training the model 


# fit the model 
history = model.fit (np.array(X_train), Y_train, batch_size = 150, verbose = 1, epoch = 3, validation_split = 0.1, shuffle = False)

print('Test_Accuracy : {:.2f}%'.format(model.evaluate(np.array(X_test),np.array(y_test))[1]*100))





f,(ax1,ax2) = plt.subplots(1,2,figsize=(12,4))
t = f.suptitle('CNN Perfomance', fontsize = 12)
f.subplots_adjust(top=0.85, wspace=0.3)

max_epoch = len(history.history['accuracy'])+1
epoch_list = list(range(1,max_epoch))
ax1.plot(epoch_list, history.history['accuracy'], label='Train Accuracy')
ax1.plot(epoch_list, history.history['val_accuracy'], label='Validation Accuracy')
ax1.set_xticks(np.arange(1, max_epoch, 3))
ax1.set_ylabel('Accuracy Value')
ax1.set_xlabel('Epoch')
ax1.set_title('Accuracy')
l1 = ax1.legend(loc="best")

ax2.plot(epoch_list, history.history['loss'], label='Train Loss')
ax2.plot(epoch_list, history.history['val_loss'], label='Validation Loss')
ax2.set_xticks(np.arange(1, max_epoch, 3))
ax2.set_ylabel('Loss Value')
ax2.set_xlabel('Epoch')
ax2.set_title('Loss')
l2 = ax2.legend(loc="best")


#Save the model
model.save('malaria_cnn.h5')
