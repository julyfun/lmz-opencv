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
