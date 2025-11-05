import numpy as np
import cv2
import matplotlib.pyplot as plt
import pandas as pd

img=cv2.imread('synthetic.JPG')
img=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

df = pd.DataFrame()
img2 = img.reshape(-1)
df['Original Pixels']  = img2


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
                filtered_image=cv2.filter2D(img,cv2.CV_8UC3,kernel)
                # its 2_D so reshape
                filtered_image = filtered_image.reshape(-1)
                df[gabor_label] = filtered_image
                num +=1


df.to_csv ('Gabor.csv')
                

