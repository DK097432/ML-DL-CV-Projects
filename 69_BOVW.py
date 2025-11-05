import cv2
import numpy as np
import os

# Get the training classes names and store them in a list
#Here we use folder names for class names

train_path = 'dataset/train' #folder names are areoplane, car, bicycle
#train_path = 'cell_images/train'
training_names = os.listdir(train_path)


# Get path to all images and save them in a list
# image_paths and the corresponding label in image_paths
image_paths = []
image_classes = []
class_id = 0

# To make it esay to list all file names in directory let us define a function
def imglist(path):
    return [os.path.join(path, f) for f in os.listdir(path)]

#Fill the placeholder empty lsts with image path,classes and add class ID numbers
for training_name in training_names:
    dir = os.path.join(train_path,training_name)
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

im_features = np.zeros((len(image_paths),k),'float32')
for i in range (len(image_paths)):
    words, distance = vq(des_list[i][1],voc)
    for w in words:
        im_features[i][w] += 1
        
# Perform Tf-Idf vectorization
nbr_occurences = np.sum( (im_features > 0) * 1,axis = 0)
idf = np.array(np.log((1.0*len(image_paths)+1)/(1.0*nbr_occurences + 1)),'float32')

# Scaling the words
#standardize features by removing the mean and scaling to unit variance
# in a way normalization
from sklearn.preprocessing import StandardScaler
stdSlr = StandardScaler().fit(im_features)
im_features = stdSlr.transform(im_features)

# Train the algorithm to discriminate vectors crresponding to positve and negative training examples
# Train the linear SVM
from sklearn.svm import LinearSVC
clf = LinearSVC(max_iter=5000)
clf.fit(im_features,np.array(image_classes))

# Train Random forest and compare how it does against SVM
#from sklearn.ensemble import RandomForestClassifier
#clf = RandomForestClassifier(n_estimators = 100,random_state = 30)
#clf.fit (im_features,np.array(image_classes))


# Save the SVM 
# Joblib dumps Python object into one file
import joblib
joblib.dump((clf,training_names, stdSlr,k , voc), "bovw.pkl",compress = 3)