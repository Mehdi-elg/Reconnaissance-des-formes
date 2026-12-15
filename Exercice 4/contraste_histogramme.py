import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("Cameraman.jpg", cv2.IMREAD_GRAYSCALE)

# img sombre tous les niveaux de gris sont multipliés par 0.35
sombre = (img * 0.35).astype(np.uint8)

# img claire niveaux resserrés puis décalés vers le blanc
claire = (img * 0.4 + 150).astype(np.uint8)

# faible contraste niveaux resserrés autour du gris moyen
faible = (img * 0.3 + 90).astype(np.uint8)

# Figure de 2 lignes et 4 colonnes
fig, axes = plt.subplots(2, 4, figsize=(14, 6))

# les quatre images, sur la même échelle (0 = noir, 255 = blanc)
axes[0, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
axes[0, 0].set_title("Bien contrastée")
axes[0, 0].axis("off")

axes[0, 1].imshow(sombre, cmap="gray", vmin=0, vmax=255)
axes[0, 1].set_title("Sombre")
axes[0, 1].axis("off")

axes[0, 2].imshow(claire, cmap="gray", vmin=0, vmax=255)
axes[0, 2].set_title("Claire")
axes[0, 2].axis("off")

axes[0, 3].imshow(faible, cmap="gray", vmin=0, vmax=255)
axes[0, 3].set_title("Faible contraste")
axes[0, 3].axis("off")

# les histogrammes (256 barres, une par niveau de gris)
axes[1, 0].hist(img.ravel(), bins=256, range=(0, 256))
axes[1, 1].hist(sombre.ravel(), bins=256, range=(0, 256))
axes[1, 2].hist(claire.ravel(), bins=256, range=(0, 256))
axes[1, 3].hist(faible.ravel(), bins=256, range=(0, 256))

plt.tight_layout()
plt.show()
