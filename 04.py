import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('gen1.png', cv2.IMREAD_GRAYSCALE)
h, w = img.shape

fft = np.fft.fft2(img)
fft_shift = np.fft.fftshift(fft)

u, v = np.meshgrid(np.arange(w) - w//2, np.arange(h) - h//2)
D = np.sqrt(u**2 + v**2)
D0 = 30
n = 2

H_butterworth_hp = 1 / (1 + (D0 / (D + 1e-10))** (2*n))

result_hp = np.fft.ifftshift(fft_shift * H_butterworth_hp)
result_hp = np.real(np.fft.ifft2(result_hp))
result_hp = np.clip(result_hp, 0, 255).astype(np.uint8)

sharpened = np.clip(img.astype(np.float32) + result_hp.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)

plt.imsave('04_butterworth_hp.png', result_hp, cmap='gray')
plt.imsave('04_sharpened.png', sharpened, cmap='gray')
