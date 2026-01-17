#set page(paper: "us-letter")
#set heading(numbering: "1.1")

#import "@preview/codly:1.3.0": *
#import "@preview/codly-languages:0.1.1": *
#show: codly-init.with()

#codly(languages: codly-languages)
#show strong: set text(weight: 900)

#set text(font: "Source Han Serif")
#show raw.where(lang: "python"): it => {
  set text(font: "0xProto Nerd Font")
  it
}

#set page(
  header: align(right)[
    第六章课程实践作业 - Mingzhu Li
  ],
  numbering: "1",
)

#align(center, text(17pt)[
  #set block(spacing: 2em)
  *第六章课程实践作业* \ \
  李明珠 2025/11/17 \ \
])

#set text(size: 11pt)

= 空间域方法滤波

== 原图分析

#figure(image("white-noise-used-to-dither.png", width: 60%), caption: "White Noise Used to Dither", supplement: [图])

图像噪声分布在每一个像素上且强度随机，为高斯噪声。用标准差验证得到 $sigma = 83.96$，符合高斯噪声的特征。

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('white-noise-used-to-dither.png', cv2.IMREAD_GRAYSCALE)

noise = img.astype(np.float32) - cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32)
std_noise = np.std(noise)
print(f'噪声标准差: {std_noise:.2f}, 类型: {"高斯噪声" if std_noise > 10 else "椒盐噪声"}')

>>> 噪声标准差: 83.96, 类型: 高斯噪声
```

== 空间域滤波

应用四种空间域滤波方法：均值滤波、高斯滤波、中值滤波和双边滤波。

#let box-img(img, width, radius) = {
  box(
    image(img, width: width),
    radius: radius,
    clip: true,
  )
}

#figure(
  grid(
    columns: (1fr, 1fr),
    rows: auto,
    gutter: 3pt,
    grid.cell(box-img("01_mean.png", 90%, 12pt)),
    grid.cell(box-img("01_gaussian.png", 90%, 12pt)),
  ),
  caption: [左:均值滤波, 右:高斯滤波],
  supplement: [图],
)

#figure(
  grid(
    columns: (1fr, 1fr),
    rows: auto,
    gutter: 3pt,
    grid.cell(box-img("01_median.png", 90%, 12pt)),
    grid.cell(box-img("01_bilateral.png", 90%, 12pt)),
  ),
  caption: [左:中值滤波, 右:双边滤波],
  supplement: [图],
)

均值滤波和高斯滤波对噪声的抑制效果较好，但均值滤波会模糊图像，高斯滤波会保留图像的边缘信息。

中值滤波擅长去除椒盐噪声，对高斯噪声的抑制效果较差。

双边滤波在平滑图像的同时保持边缘锐利。

```python
mean_filtered = cv2.blur(img, (5, 5))
gaussian_filtered = cv2.GaussianBlur(img, (5, 5), 0)
median_filtered = cv2.medianBlur(img, 5)
bilateral_filtered = cv2.bilateralFilter(img, 9, 75, 75)

plt.imsave('01_mean.png', mean_filtered, cmap='gray')
plt.imsave('01_gaussian.png', gaussian_filtered, cmap='gray')
plt.imsave('01_median.png', median_filtered, cmap='gray')
plt.imsave('01_bilateral.png', bilateral_filtered, cmap='gray')
```

#import "@preview/tablem:0.3.0": tablem, three-line-table
#align(center, table(
  columns: (auto, auto, auto, auto, auto),
  inset: 10pt,
  align: center,
  [滤波方法], [去噪效果], [边缘保持], [速度], [最佳适用场景],
  [均值滤波], [中等], [差], [快], [简单去噪],
  [高斯滤波], [好], [中等], [快], [高斯噪声去除],
  [中值滤波], [好（脉冲噪声）], [好], [中等], [椒盐噪声去除],
  [双边滤波], [好], [很好], [慢], [需要保持细节的去噪],
))

= 频域方法滤波

#figure(image("girl.png", width: 40%), caption: "Girl", supplement: [图])

== 原图分析

套用上节方法，得到的标准差为 $sigma = 15.51$，符合高斯噪声的特征。

== 频域滤波

这里采用四种频域滤波方法：理想滤波、巴特沃斯滤波、指数滤波和梯形滤波。

#figure(
  grid(
    columns: (1fr, 1fr),
    rows: auto,
    gutter: 3pt,
    grid.cell(box-img("02_ideal.png", 70%, 12pt)),
    grid.cell(box-img("02_butterworth.png", 70%, 12pt)),
  ),
  caption: [左:理想滤波, 右:巴特沃斯滤波],
  supplement: [图],
)

#figure(
  grid(
    columns: (1fr, 1fr),
    rows: auto,
    gutter: 3pt,
    grid.cell(box-img("02_exponential.png", 70%, 12pt)),
    grid.cell(box-img("02_trapezoidal.png", 70%, 12pt)),
  ),
  caption: [左:指数滤波, 右:梯形滤波],
  supplement: [图],
)

可以看出，理想滤波的伪影最严重，巴特沃斯低通滤波过度平滑，边缘稍有模糊。

指数滤波的问题是过度过于平滑，保留细节不足。梯形滤波保留了一定细节，介于理想和巴特沃斯之间，但仍有轻度伪影。


```python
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


```
