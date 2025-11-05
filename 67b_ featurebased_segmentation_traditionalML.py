import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
import pandas as pd
import glob
import pickle


# Step 1: Read Training Images and Extract Features

image_dataset = pd.DataFrame() # DataFrame to capture image features

img_path = 'Train_images/'
for image in os.listdir(img_path): # iterate through each file
    
    df = pd.DataFrame() # Temporary data Frame to capture information for each loop
    # Data Frame Resets to blank after each loop
    
    input_img = cv2.imread(img_path + image) # Read Images
    
    # Check if  the input image is RGB or grey and convert to grey if RGB
    
    if input_img.ndim == 3 and input_img.shape[-1] == 3: #checking the dimensions, if 3 then change to grayscale
        img = cv2.cvtColor(input_img,cv2.COLOR_BGR2GRAY)
    elif input_img.ndim == 2:
        img = input_img
    else:
        raise Exception ('The module works only for greyscale and RGB images!')

#########################################################################3

    # start  adding Data to DataFrame

    #Add pixel Values to the DataFrame
    pixel_values = img.reshape(-1)
    df['Pixel_Values'] = pixel_values
    df['Image_Name'] = image # Capture image name as we read Multiple Images
    
################################################################################

    num=1
    for theta in range(2):
        theta= theta/4.*np.pi
        for sigma in (1,3):
            for lamda in np.arange(0 , np.pi , np.pi/4.):
                for gamma in (0.05,0.5):
                    gabor_label = 'Gabor'+ str(num)
                # above their are 32 unique combinations of theta,sigma,lamda and gamma
                # now we have to create a kernel for each of these 32 unique combinations where the value of phi is hard coded as 0
                    kernel=cv2.getGaborKernel((9,9), sigma,theta,lamda,gamma,0,ktype=cv2.CV_32F)
                # now convolve that kernel on original image
                    filtered_image=cv2.filter2D(img,cv2.CV_8UC3,kernel)# its 2_D so reshape
                    filtered_image = filtered_image.reshape(-1)
                    df[gabor_label] = filtered_image
                    num +=1
###########################################
# Canny edge detector filter

    edges = cv2.Canny(img,100,200)
    edges1 = edges.reshape(-1)
    df['Canny Edges'] = edges1

# Other filters 

    from skimage.filters import roberts, sobel, scharr, prewitt

# Roberts
    edge_roberts = roberts(img)
    edge_roberts1= edge_roberts.reshape(-1)
    df['Roberts'] = edge_roberts1

# Sobel
    edge_sobel = sobel(img)
    edge_sobel1= edge_sobel.reshape(-1)
    df['Sobel'] = edge_sobel1

# Scharr
    edge_scharr = scharr(img)
    edge_scharr1= edge_scharr.reshape(-1)
    df['Scharr'] = edge_scharr1

# Prewitt
    edge_prewitt = prewitt(img)
    edge_prewitt1= edge_prewitt.reshape(-1)
    df['Prewitt'] = edge_prewitt1

# GAUSSIAN with sigma= 3
    from scipy import ndimage as nd
    gaussian_img  = nd.gaussian_filter(img, sigma=3)
    gaussian_img1 = gaussian_img.reshape(-1)
    df['Gaussian Sigma_3'] = gaussian_img1

# GAUSSIAN with sigma = 7
    gaussian_img2  = nd.gaussian_filter(img, sigma= 7)
    gaussian_img3 = gaussian_img2.reshape(-1)
    df['Gaussian Sigma_7'] = gaussian_img3

# MEDIAN with size=3
    median_img = nd.median_filter(img, size= 3)
    median_img1= median_img.reshape(-1)
    df['Median Size_3'] = median_img1

#############################################################################3333
    # Update DataFrame to include details for each image in loop
    image_dataset = image_dataset._append(df)
    
####################################################################

# Step 2: Read Labeled Images (masks) and create another DataFrame
# with label values and file names

mask_dataset = pd.DataFrame()

mask_path = 'C:/Users/DAWOOD/Desktop/Python/Train_masks/'
for mask in os.listdir(mask_path): # iterate through each file to perform some action
    df2 = pd.DataFrame() # Temporary DataFrame to capture Each mask in loop
    input_mask = cv2.imread(mask_path + mask)
    
    
    # Check if mask is RGB or Grey convert if RGB
    if input_mask.ndim ==3 and input_mask.shape[-1] == 3:
        label = cv2.cvtColor(input_mask,cv2.COLOR_BGR2GRAY)
    elif input_mask.ndim == 2:
        label = input_mask
    else:
        raise Exception ('The Modeule only work with Grey or RGB images!')
    
   
    
    # add pixel values to DataFrame
    label_values = label.reshape(-1)
    df2['Label_Value'] = label_values
    df2['Mask_Name'] = mask
    mask_dataset = mask_dataset._append(df2)
###############################################################################

# Step3: Get Data ready for ML Algo
# combine both Dataframes into a single dataset

dataset = pd.concat([mask_dataset,image_dataset],axis= 1)
#print(dataset.head())

# Now we donot want to include pixels with values of 0 bcz it may be segmented 

dataset = dataset[dataset.Label_Value !=0]


# STEP 4: Assign Training Features to X & Y

# Drop columns that are not relevant for training (non-feature)
Y = dataset['Label_Value'].values
X = dataset.drop(labels = ['Image_Name','Mask_Name','Label_Value'], axis=1)

#split the data in test and train
from sklearn.model_selection import train_test_split
X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size = 0.2, random_state=20)

# Import Training Classifier
from sklearn.ensemble import RandomForestClassifier

# Instantiate the model with n number of decision trees
model = RandomForestClassifier(n_estimators=50, random_state=43)

# Train the model on training data
model.fit(X_train,Y_train)


# Step 5: Check the accuracy 
from sklearn import metrics
prediction_test = model.predict(X_test)
print("Accuracy : ", metrics.accuracy_score(Y_test , prediction_test))

