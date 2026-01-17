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
    第七章课程实践作业 - Mingzhu Li
  ],
  numbering: "1",
)

#align(center, text(17pt)[
  #set block(spacing: 2em)
  *第七章课程实践作业* \ \
  李明珠 2025/11/17 \ \
])

#set text(size: 11pt)

= Prewitt 算子实现彩色图像锐化

#figure(image("helix.png", width: 70%), caption: "Helix Robot", supplement: [图])

Prewitt 算子包含垂直边缘检测和水平边缘检测 `prewitt_x` 和 `prewitt_y`，对每个 RGB 通道分别应用，然后计算梯度幅值和方向。

得到边缘后，在边缘处叠加原图，得到锐化后的图像。

#let box-img(img, width, radius) = {
  box(
    image(img, width: width),
    radius: radius,
    clip: true,
  )
}

#figure(
  image("03_edges.png", width: 70%),
  caption: "Prewitt 算子边缘检测",
  supplement: [图],
)

#figure(
  image("03_sharpened.png", width: 70%),
  caption: "锐化后的图像",
  supplement: [图],
)

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('helix.png')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

prewitt_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
prewitt_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)

edges = np.zeros_like(img_rgb, dtype=np.float32)
for i in range(3):
    gx = cv2.filter2D(img_rgb[:, :, i].astype(np.float32), -1, prewitt_x)
    gy = cv2.filter2D(img_rgb[:, :, i].astype(np.float32), -1, prewitt_y)
    edges[:, :, i] = np.sqrt(gx**2 + gy**2)

edges = np.clip(edges, 0, 255).astype(np.uint8)

sharpened = np.clip(img_rgb.astype(np.float32) + edges.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)

plt.imsave('03_edges.png', edges)
plt.imsave('03_sharpened.png', sharpened)
```

= 巴特沃斯高通滤波

这种滤波器在边缘处保留了更多细节，但可能保留部分低频成分。

#figure(image("gen1.png", width: 60%), caption: "非夕机器人 x Gen0", supplement: [图])

#figure(
  image("04_butterworth_hp.png", width: 60%),
  caption: "巴特沃斯高通滤波",
  supplement: [图],
)

#figure(
  image("04_sharpened.png", width: 60%),
  caption: "锐化后的图像",
  supplement: [图],
)

```python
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

```
