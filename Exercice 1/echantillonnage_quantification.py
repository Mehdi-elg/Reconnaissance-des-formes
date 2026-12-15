import cv2
import matplotlib.pyplot as plt

img = cv2.imread("Cameraman.jpg", cv2.IMREAD_GRAYSCALE)

# image originale dans une première fenêtre
plt.figure()
plt.imshow(img, cmap="gray", vmin=0, vmax=255)
plt.title("Image originale (256×256 pixels)")
plt.axis("off")

# l'image fait 256 x 256 donc la version 512 est juste agrandie
ech512 = cv2.resize(img, (512, 512), interpolation=cv2.INTER_NEAREST)

# les autres sont réduites par moyenne des pixels puis agrandies au plus proche voisin
ech128 = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
ech128 = cv2.resize(ech128, (512, 512), interpolation=cv2.INTER_NEAREST)

ech32 = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
ech32 = cv2.resize(ech32, (512, 512), interpolation=cv2.INTER_NEAREST)

ech16 = cv2.resize(img, (16, 16), interpolation=cv2.INTER_AREA)
ech16 = cv2.resize(ech16, (512, 512), interpolation=cv2.INTER_NEAREST)

# quantification chaque pixel garde le niveau bas de son intervalle
q16 = (img // 16) * 16
q4 = (img // 64) * 64
q2 = (img // 128) * 128

# Figure de 2 lignes et 4 colonnes
fig, axes = plt.subplots(2, 4, figsize=(14, 7))

# l'échantillonnage en haut
axes[0, 0].imshow(ech512, cmap="gray", vmin=0, vmax=255)
axes[0, 0].set_title("512×512 pixels")
axes[0, 0].axis("off")

axes[0, 1].imshow(ech128, cmap="gray", vmin=0, vmax=255)
axes[0, 1].set_title("128×128 pixels")
axes[0, 1].axis("off")

axes[0, 2].imshow(ech32, cmap="gray", vmin=0, vmax=255)
axes[0, 2].set_title("32×32 pixels")
axes[0, 2].axis("off")

axes[0, 3].imshow(ech16, cmap="gray", vmin=0, vmax=255)
axes[0, 3].set_title("16×16 pixels")
axes[0, 3].axis("off")

# la quantification en bas
axes[1, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
axes[1, 0].set_title("256 niveaux (8 bits)")
axes[1, 0].axis("off")

axes[1, 1].imshow(q16, cmap="gray", vmin=0, vmax=255)
axes[1, 1].set_title("16 niveaux (4 bits)")
axes[1, 1].axis("off")

axes[1, 2].imshow(q4, cmap="gray", vmin=0, vmax=255)
axes[1, 2].set_title("4 niveaux (2 bits)")
axes[1, 2].axis("off")

axes[1, 3].imshow(q2, cmap="gray", vmin=0, vmax=255)
axes[1, 3].set_title("2 niveaux (1 bit)")
axes[1, 3].axis("off")

plt.tight_layout()
plt.show()
