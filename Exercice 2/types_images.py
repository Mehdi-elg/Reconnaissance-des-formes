import cv2
import matplotlib.pyplot as plt

img = cv2.imread("astronaute.jpeg")

# opencv lit en BGR alors que matplotlib attend du RGB
couleur = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# niveaux de gris sur 8 bits
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# binaire sur 1 bit avec un seuil à 100 (1 = blanc, 0 = noir)
_, binaire = cv2.threshold(gris, 100, 1, cv2.THRESH_BINARY)

# séparation des canaux rouge, vert et bleu
rouge, vert, bleu = cv2.split(couleur)

# Figure de 1 ligne et 6 colonnes
fig, axes = plt.subplots(1, 6, figsize=(18, 4))

axes[0].imshow(couleur)
axes[0].set_title("Couleur : 3 × 8 bits")
axes[0].axis("off")

axes[1].imshow(gris, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Gris : 8 bits")
axes[1].axis("off")

axes[2].imshow(binaire, cmap="gray", vmin=0, vmax=1)
axes[2].set_title("Binaire : 1 bit")
axes[2].axis("off")

# chaque canal dans sa couleur, le _r met 0 en foncé et 255 en clair
axes[3].imshow(rouge, cmap="Reds_r", vmin=0, vmax=255)
axes[3].set_title("Canal R")
axes[3].axis("off")

axes[4].imshow(vert, cmap="Greens_r", vmin=0, vmax=255)
axes[4].set_title("Canal G")
axes[4].axis("off")

axes[5].imshow(bleu, cmap="Blues_r", vmin=0, vmax=255)
axes[5].set_title("Canal B")
axes[5].axis("off")

plt.tight_layout()
plt.show()
