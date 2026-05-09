import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

# =====================================================
# 1. CHARGER IMAGE (TODO1 et TODO2 complétés)
# =====================================================

def image_load(image_path, channel):
    """
    channel: 1 pour grayscale, 3 pour RGB
    """
    assert os.path.exists(image_path), f"Image introuvable: {image_path}"
    
    if channel == 1:  # Grayscale
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        assert image is not None, "Erreur: Impossible de charger l'image en niveaux de gris"
        assert len(image.shape) == 2, "Erreur: L'image chargée n'est pas en niveaux de gris"
        print("✅ Image Gray chargée")
        return image
    
    elif channel == 3:  # RGB
        image = cv2.imread(image_path)
        assert image is not None, "Erreur: Impossible de charger l'image RGB"
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        assert len(image.shape) == 3 and image.shape[2] == 3, "Erreur: L'image chargée n'est pas RGB"
        print("✅ Image RGB chargée")
        return image
    
    else:
        raise ValueError("channel doit être 1 (Gray) ou 3 (RGB)")


# =====================================================
# 2. CONVOLUTION CHANNEL
# =====================================================

def convolve_channel(image, kernel):
    # Assertions pour valider les dimensions
    assert image.shape[0] >= kernel.shape[0], "L'image est trop petite pour le noyau en hauteur"
    assert image.shape[1] >= kernel.shape[1], "L'image est trop petite pour le noyau en largeur"
    
    # Dimensions de l'image et du noyau
    img_height, img_width = image.shape
    kernel_height, kernel_width = kernel.shape
    pad_height, pad_width = kernel_height // 2, kernel_width // 2
    
    # Ajouter un padding pour gérer les bords
    padded_image = np.pad(image, ((pad_height, pad_height), (pad_width, pad_width)), mode='constant')
    output = np.zeros_like(image, dtype=np.float32)
    
    # Appliquer la convolution
    for i in range(img_height):
        for j in range(img_width):
            region = padded_image[i:i + kernel_height, j:j + kernel_width]
            output[i, j] = np.sum(region * kernel)
    
    # TODO: Ajouter les assertions pour la taille de la sortie
    assert output.shape == image.shape, f"Erreur: taille sortie {output.shape} != taille image {image.shape}"
    
    return output


# =====================================================
# 3. APPLY CONVOLUTION
# =====================================================

def apply_convolution(image, kernel):
    # Assertions pour valider les entrées
    assert isinstance(image, np.ndarray), "L'image doit être un tableau NumPy"
    assert isinstance(kernel, np.ndarray), "Le noyau doit être un tableau NumPy"
    assert len(kernel.shape) == 2, "Le noyau doit être une matrice 2D"
    assert kernel.shape[0] == kernel.shape[1], "Le noyau doit être carré"
    assert kernel.shape[0] % 2 == 1, "Le noyau doit avoir une taille impaire"
    assert len(image.shape) in [2, 3], "L'image doit être en niveaux de gris (2D) ou RGB (3D)"
    
    if len(image.shape) == 3:  # Image RGB
        assert image.shape[2] == 3, "L'image RGB doit avoir 3 canaux"
        height, width, channels = image.shape
        output = np.zeros_like(image, dtype=np.float32)
        # Appliquer le filtre sur chaque canal
        for c in range(channels):
            output[:, :, c] = convolve_channel(image[:, :, c], kernel)
    else:  # Image en niveaux de gris
        output = convolve_channel(image, kernel)
    
    # TODO: Ajouter assertions pour taille sortie
    assert output.shape == image.shape, f"Erreur: output shape {output.shape} != input shape {image.shape}"
    
    # Normaliser pour éviter des valeurs hors plage [0, 255]
    output = np.clip(output, 0, 255).astype(np.uint8)
    return output


# =====================================================
# 4. DISPLAY IMAGES (MODIFIÉE: sauvegarde au lieu de show)
# =====================================================

def display_images(images, titles):
    """
    Affiche plusieurs images dans une seule figure et sauvegarde
    """
    n = len(images)
    cols = 4 if n > 4 else n
    rows = (n + cols - 1) // cols
    
    plt.figure(figsize=(16, 4 * rows))
    
    for i in range(n):
        plt.subplot(rows, cols, i + 1)
        
        if len(images[i].shape) == 2:
            plt.imshow(images[i], cmap='gray')
        else:
            plt.imshow(images[i])
        
        plt.title(titles[i], fontsize=10)
        plt.axis('off')
    
    plt.tight_layout()
    
    # Sauvegarde automatique au lieu de plt.show()
    if len(images[0].shape) == 2:
        plt.savefig("results/figure_grayscale.png", dpi=150, bbox_inches='tight')
        print("📸 Figure Grayscale sauvegardée: results/figure_grayscale.png")
    else:
        plt.savefig("results/figure_rgb.png", dpi=150, bbox_inches='tight')
        print("📸 Figure RGB sauvegardée: results/figure_rgb.png")
    
    plt.close()  # Fermer la figure (pas de blocage)


# =====================================================
# 5. DÉFINITION DES FILTRES (tous + aléatoires + grandes tailles)
# =====================================================

np.random.seed(42)  # seed fixe pour reproductibilité

# Filtres 3x3
blur_kernel = np.ones((3,3)) / 9
sobel_horizontal = np.array([[-1,0,1], [-2,0,2], [-1,0,1]])
sobel_vertical = np.array([[-1,-2,-1], [0,0,0], [1,2,1]])
sharpen_kernel = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])
edge_kernel = np.array([[-1,-1,-1], [-1,8,-1], [-1,-1,-1]])
emboss_kernel = np.array([[-2,-1,0], [-1,1,1], [0,1,2]])
random_kernel_3x3 = np.random.randn(3,3)

# Filtres 5x5 (flou plus grand)
blur_5x5 = np.ones((5,5)) / 25
random_5x5 = np.random.randn(5,5)

# Filtres 7x7 (flou plus grand)
blur_7x7 = np.ones((7,7)) / 49
random_7x7 = np.random.randn(7,7)

# Filtre de netteté personnalisé (5x5)
sharpen_5x5 = np.array([[-1,-1,-1,-1,-1],
                         [-1,2,2,2,-1],
                         [-1,2,8,2,-1],
                         [-1,2,2,2,-1],
                         [-1,-1,-1,-1,-1]]) / 4

# Liste de tous les filtres (pour l'affichage en une seule figure)
all_filters_names = [
    "Original", "Blur 3x3", "Sobel H", "Sobel V",
    "Sharpen", "Edge", "Emboss", "Random 3x3",
    "Blur 5x5", "Blur 7x7", "Random 5x5", "Random 7x7", "Sharpen 5x5"
]

all_filters_kernels = [
    None,  # Original (pas de kernel)
    blur_kernel,
    sobel_horizontal,
    sobel_vertical,
    sharpen_kernel,
    edge_kernel,
    emboss_kernel,
    random_kernel_3x3,
    blur_5x5,
    blur_7x7,
    random_5x5,
    random_7x7,
    sharpen_5x5
]


# =====================================================
# 6. MAIN
# =====================================================

if __name__ == "__main__":
    
    print("=" * 60)
    print("TP CONVOLUTION - ML2 AILS6 2025-2026")
    print("=" * 60)
    
    # Créer dossier results
    if not os.path.exists("results"):
        os.makedirs("results")
    
    # Charger les images (à modifier selon vos fichiers)
    # Télécharger depuis: https://www.hlevkin.com/hlevkin/06testimages.htm
    rgb_image = image_load("images/lenna.bmp", channel=3)
    gray_image = image_load("images/cameraman.bmp", channel=1)
    
    print(f"\n📸 Image RGB: {rgb_image.shape}")
    print(f"📸 Image Gray: {gray_image.shape}")
    
    # =========================================
    # APPLICATION SUR IMAGE GRAYSCALE
    # =========================================
    
    print("\n" + "=" * 60)
    print("APPLICATION SUR IMAGE GRAYSCALE")
    print("=" * 60)
    
    gray_results = [gray_image]  # Original en premier
    
    for i in range(1, len(all_filters_kernels)):
        kernel = all_filters_kernels[i]
        filtered = apply_convolution(gray_image, kernel)
        gray_results.append(filtered)
        print(f"  ✓ {all_filters_names[i]}")
    
    # Affichage (sauvegarde figure)
    display_images(gray_results, all_filters_names)
    
    # Sauvegarde individuelle
    for i in range(1, len(gray_results)):
        name = all_filters_names[i]
        filename = f"results/gray_{name.lower().replace(' ', '_')}.jpg"
        cv2.imwrite(filename, gray_results[i])
        print(f"  💾 Sauvegardé: {filename}")
    
    # =========================================
    # APPLICATION SUR IMAGE RGB
    # =========================================
    
    print("\n" + "=" * 60)
    print("APPLICATION SUR IMAGE RGB")
    print("=" * 60)
    
    rgb_results = [rgb_image]  # Original en premier
    
    for i in range(1, len(all_filters_kernels)):
        kernel = all_filters_kernels[i]
        filtered = apply_convolution(rgb_image, kernel)
        rgb_results.append(filtered)
        print(f"  ✓ {all_filters_names[i]}")
    
    # Affichage (sauvegarde figure)
    display_images(rgb_results, all_filters_names)
    
    # Sauvegarde individuelle
    for i in range(1, len(rgb_results)):
        name = all_filters_names[i]
        filename = f"results/rgb_{name.lower().replace(' ', '_')}.jpg"
        img_bgr = cv2.cvtColor(rgb_results[i], cv2.COLOR_RGB2BGR)
        cv2.imwrite(filename, img_bgr)
        print(f"  💾 Sauvegardé: {filename}")
    
    # =========================================
    # RÉPONSES AUX QUESTIONS (affichées dans console)
    # =========================================
    
    print("\n" + "=" * 60)
    print("RÉPONSES AUX QUESTIONS DU TP")
    print("=" * 60)
    
    print("\n📖 1. ÉTUDE THÉORIQUE:")
    print("-" * 40)
    print("""  
    📌 Équation de convolution:
    (I * K)(i,j) = Σ Σ I(i+m, j+n) × K(m,n)
    
    C'est un produit de convolution où le noyau K glisse sur l'image I.
    Pour chaque pixel (i,j), on calcule la somme pondérée des voisins.
    
    📌 Effet des noyaux:
    
    • BLUR (moyenne): Chaque pixel devient la moyenne de ses voisins.
      → Réduit le bruit, adoucit l'image.
    
    • SOBEL HORIZONTAL: Détecte les variations verticales d'intensité.
      → Met en évidence les contours horizontaux.
    
    • SOBEL VERTICAL: Détecte les variations horizontales d'intensité.
      → Met en évidence les contours verticaux.
    """)
    
    print("\n🔬 3. RAPPEL - COMPARAISON SOBEL H vs V:")
    print("-" * 40)
    print("""
    • Sobel H ([-1,0,1], [-2,0,2], [-1,0,1]) :
      → Détecte les arêtes verticales (variation horizontale d'intensité)
      → Répond fortement aux bords horizontaux
    
    • Sobel V ([-1,-2,-1], [0,0,0], [1,2,1]) :
      → Détecte les arêtes horizontales (variation verticale d'intensité)
      → Répond fortement aux bords verticaux
    
    • Les deux sont complémentaires pour détecter tous les contours.
    """)
    
    print("\n" + "=" * 60)
    print("✅ TP TERMINÉ! Voir dossier 'results/' pour toutes les images")
    print("📁 N'oubliez pas de rédiger l'article IMRAD en Anglais")
    print("=" * 60)