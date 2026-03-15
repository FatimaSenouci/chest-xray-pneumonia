import matplotlib.pyplot as plt
import os
from PIL import Image

# Dossier contenant les Grad-CAM
gradcam_dir = '/kaggle/working/gradcam_results'

# Dossier contenant les images originales du test set
original_dir = '/kaggle/input/datasets/yusufmurtaza01/chest-xray-pneumonia-balanced-dataset/test'

# On récupère toutes les classes et images originales
original_images = []
for cls in sorted(os.listdir(original_dir)):
    cls_path = os.path.join(original_dir, cls)
    if os.path.isdir(cls_path):
        for img_name in sorted(os.listdir(cls_path)):
            original_images.append((cls, os.path.join(cls_path, img_name)))

# Liste des images Grad-CAM
gradcam_images = sorted(os.listdir(gradcam_dir))

# Nombre d’images à afficher par ligne
cols = 2  # original à gauche, Grad-CAM à droite
rows = len(gradcam_images)  # une ligne par image

plt.figure(figsize=(10, 5 * rows))

for i, img_name in enumerate(gradcam_images):
    # Grad-CAM
    gradcam_path = os.path.join(gradcam_dir, img_name)
    gradcam_img = Image.open(gradcam_path)

    # Image originale (on suppose que le nom de l'image correspond)
    # Si tes noms diffèrent, adapte le mapping
    orig_cls, orig_path = original_images[i]
    orig_img = Image.open(orig_path)

    # Affichage de l'image originale
    plt.subplot(rows, cols, i * 2 + 1)
    plt.imshow(orig_img, cmap='gray')
    plt.title(f"Original ({orig_cls})")
    plt.axis('off')

    # Affichage de la Grad-CAM
    plt.subplot(rows, cols, i * 2 + 2)
    plt.imshow(gradcam_img)
    plt.title("Grad-CAM")
    plt.axis('off')

plt.tight_layout()
plt.show()