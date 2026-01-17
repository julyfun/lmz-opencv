import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('white-noise-used-to-dither.png', cv2.IMREAD_GRAYSCALE)

# 分析噪声性质 计算噪声统计特征
noise = img.astype(np.float32) - cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32)
std_noise = np.std(noise)
print(f'噪声标准差: {std_noise:.2f}, 类型: {"高斯噪声" if std_noise > 10 else "椒盐噪声"}')

# 应用四种空间域滤波方法
mean_filtered = cv2.blur(img, (5, 5))
gaussian_filtered = cv2.GaussianBlur(img, (5, 5), 0)
median_filtered = cv2.medianBlur(img, 5)
bilateral_filtered = cv2.bilateralFilter(img, 9, 75, 75)

# 保存每个滤波结果图像
plt.imsave('01_mean.png', mean_filtered, cmap='gray')
plt.imsave('01_gaussian.png', gaussian_filtered, cmap='gray')
plt.imsave('01_median.png', median_filtered, cmap='gray')
plt.imsave('01_bilateral.png', bilateral_filtered, cmap='gray')

