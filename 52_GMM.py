import numpy as np
import cv2

img=cv2.imread('Alloy_noisy.jpg')

img2= img.reshape((-1,3))

from sklearn.mixture import GaussianMixture as GMM

gmm_model= GMM(n_components=2,covariance_type= 'tied')

model_fit=gmm_model.fit(img2)

gmm_labels=gmm_model.predict(img2)

original_shape = img.shape

segmented = gmm_labels.reshape(original_shape[0],original_shape[1])

cv2.imwrite('GMM segmented_image.jpg', segmented)