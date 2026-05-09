# TP Convolution - ML2 AILS6 (2025-2026)

## Description

Ce projet implémente des **filtres de convolution** sur des images en niveaux de gris et RGB dans le cadre du TP ML2 AILS6.

L'objectif est de comprendre le principe de la convolution et d'analyser l'effet de différents noyaux (filtres) sur les images.

## Filtres implémentés

| Filtre | Taille | Effet |
|--------|--------|-------|
| Blur (flou) | 3×3, 5×5, 7×7 | Lissage, réduction de bruit |
| Sobel Horizontal | 3×3 | Détection des contours horizontaux |
| Sobel Vertical | 3×3 | Détection des contours verticaux |
| Sharpen (netteté) | 3×3 | Renforcement des détails |
| Edge (Laplacien) | 3×3 | Détection de tous les contours |
| Emboss (relief) | 3×3 | Effet 3D / relief |
| Random (aléatoire) | 3×3, 5×5, 7×7 | Bruit (démonstration) |

## Images testées

Les images sont disponibles sur : https://www.hlevkin.com/hlevkin/06testimages.htm

- **lenna.bmp** (512×512, RGB)
- **cameraman.bmp** (256×256, Grayscale)

## Structure du projet
