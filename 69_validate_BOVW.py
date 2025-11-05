import cv2
import numpy as np
import os
import pylab as pl
from sklearn.metrics import confusion_matrix, accuracy_score
import joblib

# Get the training classes names and store them in a list
#Here we use folder names for class names

# Load the classifier, class names, scaler, number of clusters and vocabulary 
#from stored pickle file (generated during training)
clf, classes_names, stdSlr, k, voc = joblib.load("bovw.pkl")


test_path = 'dataset/test' #folder names are areoplane, car, bicycle
#train_path = 'cell_images/train'
testing_names = os.listdir(test_path)


# Get path to all images and save them in a list
# image_paths and the corresponding label in image_paths
image_paths = []
image_classes = []
class_id = 0

# To make it esay to list all file names in directory let us define a function
def imglist(path):
    return [os.path.join(path, f) for f in os.listdir(path)]

#Fill the placeholder empty lsts with image path,classes and add class ID numbers
for testing_name in testing_names:
    dir = os.path.join(test_path,testing_name)
    class_path = imglist(dir)
    image_paths+= class_path
    image_classes += [class_id]*len(class_path)
    class_id+= 1
    
    
    
# Create Feature Extraction and Keypoint detector objects
  # SIFT is not available in OpenCV 
# Create list where all the descriptors will be stored
des_list = []

# BRISK is a good replacement to SIFT. ORB also works but not here
brisk = cv2.BRISK_create(30)

for image_path in image_paths:
    im = cv2.imread(image_path)
    kpts , des = brisk.detectAndCompute(im,None)
    des_list.append ((image_path, des))
    
    
# Stack all the descriptors vertically in a numpy array
descriptors = des_list[0][1]
for image_path , descriptor in des_list[1:]:
    descriptors = np.vstack((descriptors, descriptor))
    

# K-Means Works only on float, so convert the integers to float
descriptors_float = descriptors.astype(float)

# Perform K-Means Clustering and vector Quantization
from scipy.cluster.vq import kmeans,vq

k = 200 # no of clusters
voc, variance = kmeans(descriptors_float,k,1)

# Calculate the histogram of features and represent them as vector
# vq Assigns codes from a code book to observations

test_features = np.zeros((len(image_paths),k),'float32')
for i in range (len(image_paths)):
    words, distance = vq(des_list[i][1],voc)
    for w in words:
        test_features[i][w] += 1
        
# Perform Tf-Idf vectorization
nbr_occurences = np.sum( (test_features > 0) * 1,axis = 0)
idf = np.array(np.log((1.0*len(image_paths)+1)/(1.0*nbr_occurences + 1)),'float32')

# Scaling the words
#standardize features by removing the mean and scaling to unit variance
# in a way normalization
from sklearn.preprocessing import StandardScaler
stdSlr = StandardScaler().fit(test_features)
#test_features = stdSlr.transform(test_features)

############ Until Here most of the above code is similiar to Train except K-Means#######################

# Report true class names so they can be compared eith predicted calsses
true_class = [classes_names[i] for i in image_classes]
# Perform the predictions and report the predicted values 
predictions = [classes_names[i] for i in clf.predict(test_features)]


# Print the true class and Prediction
print('True class = ' + str(true_class))
print('Prediction = ' + str(predictions))

#################################################3
# to make it eay to understand the accuracy let us print the confusion matrix

def showconfusionmatrix(cm):
    pl.matshow(cm)
    pl.title('Confusion Matrix')
    pl.colorbar()
    pl.show()
    
accuracy = accuracy_score(true_class,predictions)
print('Accuracy = ', accuracy)
cm = confusion_matrix(true_class, predictions)
print(cm)

showconfusionmatrix(cm)
#################################################

# for classificatio of unkown files we can print predictions 
# Print the predictions
#print('Image = ', image_paths)
#print('Predictions = ', +str(predictions))
# np.transpose to save data into columns, otherwise saving in rows

#np.savetxt('my_data.csv_69',np.transpose([image_paths, predictions]),fmt = '%s',delimiter='')