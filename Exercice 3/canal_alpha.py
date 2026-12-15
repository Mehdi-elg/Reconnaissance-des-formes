import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("astronaute.jpeg")

# opencv lit en BGR alors que matplotlib attend du RGB
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# canal alpha artificiel de 0 (transparent) à gauche à 255 (opaque) à droite
ligne = np.linspace(0, 255, img.shape[1])
alpha = np.tile(ligne, (img.shape[0], 1))
alpha = alpha.astype(np.uint8)

# image RGBA avec les canaux rouge, vert, bleu et alpha
r, g, b = cv2.split(img)
rgba = cv2.merge([r, g, b, alpha])
print(rgba.shape)

# comp sur un fond vert
fond = np.zeros_like(img)
fond[:, :] = (110, 160, 130)
a = rgba[:, :, 3] / 255
a = a[:, :, np.newaxis]
compose = a * rgba[:, :, :3] + (1 - a) * fond
compose = compose.astype(np.uint8)

# Figure de 1 ligne et 2 colonnes
fig, axes = plt.subplots(1, 2, figsize=(10, 6))

axes[0].imshow(compose)
axes[0].set_title("img RGBA sur fond vert")
axes[0].axis("off")

axes[1].imshow(alpha, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("canal alpha : 0 = transparent, 255 = opaque")
axes[1].axis("off")

plt.tight_layout()
plt.show()
