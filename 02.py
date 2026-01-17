import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('girl.png', cv2.IMREAD_GRAYSCALE)
h, w = img.shape

noise = img.astype(np.float32) - cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32)
std_noise = np.std(noise)
print(f'噪声标准差: {std_noise:.2f}, 类型: {"高斯噪声" if std_noise > 10 else "椒盐噪声"}')

fft = np.fft.fft2(img)
fft_shift = np.fft.fftshift(fft)

u, v = np.meshgrid(np.arange(w) - w//2, np.arange(h) - h//2)
D = np.sqrt(u**2 + v**2)
D0 = 30

H_ideal = (D <= D0).astype(np.float32)
H_butterworth = 1 / (1 + (D / D0)**4)
H_exponential = np.exp(-(D / D0)**2)
D1 = D0 * 0.7
H_trapezoidal = np.where(D <= D1, 1, np.where(D >= D0, 0, (D0 - D) / (D0 - D1)))

result_ideal = np.fft.ifftshift(fft_shift * H_ideal)
result_ideal = np.real(np.fft.ifft2(result_ideal))

result_butterworth = np.fft.ifftshift(fft_shift * H_butterworth)
result_butterworth = np.real(np.fft.ifft2(result_butterworth))

result_exponential = np.fft.ifftshift(fft_shift * H_exponential)
result_exponential = np.real(np.fft.ifft2(result_exponential))

result_trapezoidal = np.fft.ifftshift(fft_shift * H_trapezoidal)
result_trapezoidal = np.real(np.fft.ifft2(result_trapezoidal))

plt.imsave('02_ideal.png', np.clip(result_ideal, 0, 255), cmap='gray')
plt.imsave('02_butterworth.png', np.clip(result_butterworth, 0, 255), cmap='gray')
plt.imsave('02_exponential.png', np.clip(result_exponential, 0, 255), cmap='gray')
plt.imsave('02_trapezoidal.png', np.clip(result_trapezoidal, 0, 255), cmap='gray')

