import numpy as np
import cv2
import pandas as pd




def feature_extraction(img):
    df = pd.DataFrame()

# Now start adding features
# Feature#1 is the most important and is Pixel

# add original values to the dataframe as feature#1
    img2 = img.reshape(-1)# changes 2D image to 1D so that we can enter it in column

    df['Original Image'] = img2

# Add other features

# First-set -> Gabor Feature

    num=1
    for theta in range(2):
        theta= theta/4.*np.pi
        for sigma in (3,5):
            for lamda in np.arange(0 , np.pi , np.pi/4.):
                for gamma in (0.05,0.5):
                    gabor_label = 'Gabor'+ str(num)
                # above their are 32 unique combinations of theta,sigma,lamda and gamma
                # now we have to create a kernel for each of these 32 unique combinations where the value of phi is hard coded as 0
                    kernel=cv2.getGaborKernel((5,5), sigma,theta,lamda,gamma,0,ktype=cv2.CV_32F)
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
    
    return df

import glob
import pickle
from matplotlib import pyplot as plt

filename = 'sandstone_model'
load_model = pickle.load(open(filename,'rb'))

path = 'Train_images/*.tif'
for file in glob.glob(path):
    img1=cv2.imread(file)
    img = cv2.cvtColor(img1,cv2.COLOR_BGR2GRAY)
# Now we do feature extraction
    X = feature_extraction(img)
    result = load_model.predict(X)
    segmented = result.reshape((img.shape))
    name = file.split('e_')
    plt.imsave('C:/Users/DAWOOD/Desktop/Python/Segmented/'+name[1], segmented,cmap = 'jet')

