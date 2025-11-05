import numpy as np
import cv2
from matplotlib import pyplot as plt


img=cv2.imread('Alloy_noisy.jpg')

img2= img.reshape((-1,3))

from sklearn.mixture import GaussianMixture as GMM

n_components=np.arange(1,10)

gmm_model= [GMM(n,covariance_type='tied').fit(img2) for n in n_components]


#plt.plot(n_components,[m.bic(img2)for m in gmm_model],label='BIC')
plt.plot(n_components,[m.aic(img2) for m in gmm_model],label='AIC')
plt.xlabel('n_components')
plt.show()

