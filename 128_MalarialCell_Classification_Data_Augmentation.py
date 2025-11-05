from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D
from keras.layers import Activation, Dropout, Flatten, Dense

SIZE = 150

INPUT_SHAPE = (SIZE,SIZE, 3)

model = Sequential()
model.add(Conv2D(32, (3,3), input_shape = INPUT_SHAPE))
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size = (2,2)))

model.add(Conv2D(32,(3,3)))
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size = (2,2)))

model.add(Conv2D(64,(3,3)))
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size = (2,2)))

model.add(Flatten())
model.add(Dense(64))
model.add(Activation('relu'))
model.add(Dropout(0.5))
model.add(Dense(1))
model.add(Activation('sigmoid'))

model.compile(loss = 'binary_crossentropy',
              optimizer = 'rmsprop',
              metrics = ['accuracy'])

print(model.summary())

batch_size = 16

#Let's prepare our data. We will use .flow_from_directory() 
#to generate batches of image data (and their labels) 
#directly from our png in their respective folders.

# this is the augmentation configuration we will use for training

train_datagen= ImageDataGenerator(
    rescale = 1./255,
    rotation_range = 40,
    shear_range = 0.2,
    zoom_range = 0.2,
    horizontal_flip = True,
    fill_mode = 'constant'
)

# this is the augmentation configuration we will use for validation:
# only rescaling. But you can try other operations

validation_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    'cell_images/training',
    target_size = (150,150),
    batch_size = batch_size,
    class_mode = 'binary'
)

validation_generator = validation_datagen.flow_from_directory(
    'cell_images/validation',
    target_size = (150,150),
    batch_size = batch_size,
    class_mode = 'binary'
)

from keras.callbacks import ModelCheckpoint

#filepath = 'saved_models/weight-improvement-{epoch:02d}-{val_acc;.2f}.keras'
#checkpoint = ModelCheckpoint(filepath, monitor= 'val_acc', verbose=1, save_best_only = True, mode='max')
#callbacks_list = [checkpoint]

model.fit(
    train_generator,
    steps_per_epoch = 2000// batch_size
    ,epochs=10,
    validation_data = validation_generator,
    validation_steps = 800 // batch_size,
    
)

model.save('malaria_augmented_model.h5')

"""
#To continue training, by modifying weights to existing model.
#The saved model can be reinstated.
from keras.models import load_model
new_model = load_model('malaria_augmented_model.h5')
results = new_model.evaluate_generator(validation_generator)
print(" validation loss and accuracy are", results)

new_model.fit_generator(
        train_generator,
        steps_per_epoch=2000 // batch_size,    #The 2 slashes division return rounded integer
        epochs=5,
        validation_data=validation_generator,
        validation_steps=800 // batch_size,
        callbacks=callbacks_list)

model.save('malaria_augmented_model_updated.h5') 

"""