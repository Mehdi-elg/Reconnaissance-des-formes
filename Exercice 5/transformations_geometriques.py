import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("Cameraman.jpg", cv2.IMREAD_GRAYSCALE)

# l'image fait 256 x 256 donc on l'agrandit en 512 x 512
img = cv2.resize(img, (512, 512))

# translation de 80 pixels vers la droite et 40 vers le bas
M = np.float32([[1, 0, 80], [0, 1, 40]])
translation = cv2.warpAffine(img, M, (512, 512))

# rotation de 30 degrés autour du centre sans zoom
M = cv2.getRotationMatrix2D((256, 256), 30, 1)
rotation = cv2.warpAffine(img, M, (512, 512))

# réduction à 128 x 128
reduite = cv2.resize(img, (128, 128))

# Figure de 1 ligne et 4 colonnes
fig, axes = plt.subplots(1, 4, figsize=(16, 4))

# les quatre images, sur la même échelle (0 = noir, 255 = blanc)
axes[0].imshow(img, cmap="gray", vmin=0, vmax=255)
axes[0].set_title("Originale 512×512")
axes[0].axis("off")

axes[1].imshow(translation, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Translation (80, 40)")
axes[1].axis("off")

axes[2].imshow(rotation, cmap="gray", vmin=0, vmax=255)
axes[2].set_title("Rotation 30°")
axes[2].axis("off")

axes[3].imshow(reduite, cmap="gray", vmin=0, vmax=255)
axes[3].set_title("Réduite ×0,25 (128×128)")
axes[3].axis("off")

plt.tight_layout()
plt.show()
