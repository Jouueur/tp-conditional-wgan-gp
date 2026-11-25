# Conditional WGAN-GP – Visages blonds ou non (CelebA)

TP 2.3 du cours *Introduction to Deep Generative Models* : un **WGAN-GP conditionnel** en **PyTorch**, qui génère des visages (64 × 64) en choisissant un attribut, ici **cheveux blonds ou non** (`Blond_Hair`), à partir du dataset [CelebA](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset).

📓 Notebook : [`Brosset_TP_2_3_Conditional_WGAN_GP.ipynb`](Brosset_TP_2_3_Conditional_WGAN_GP.ipynb)

## Idée

Même principe que le WGAN-GP (TP 2.2), mais on donne aussi un **label** aux deux réseaux :
- le **générateur** reçoit le bruit z **+ le label** (one-hot) et doit produire une image avec cet attribut ;
- le **critique** reçoit l'image **+ le label** (recopié sur 64 × 64 et ajouté en canaux) et vérifie que l'image est réaliste **et** correspond au label.

On peut ensuite choisir le label à la génération : `label=1` → cheveux blonds, `label=0` → pas blonds.

## Modèle

- **Critique** : entrée 3 + 2 canaux, 5 convolutions (→ 64 → 128 → 256 → 512 → 1), BatchNorm, LeakyReLU, Dropout, sortie linéaire
- **Générateur** : bruit z (32 dimensions) + label → 5 convolutions transposées, BatchNorm, LeakyReLU, sortie `Tanh`
- **Entraînement** : Adam (lr = 5e-5, β = (0.5, 0.999)), λ_GP = 10, 3 pas du critique par pas du générateur

## Résultats

**Courbes d'entraînement** (1 époque, 1583 itérations) : stables au début, puis de plus en plus instables. Une seule époque ne suffit pas pour conclure.

![Training losses](images/training_losses.png)

**Visages générés** (avec les poids pré-entraînés fournis) : avec `label=1` les cheveux sont surtout blonds, avec `label=0` surtout foncés, donc le conditionnement fonctionne. Les images restent floues.

![Generated label 1](images/generated_label1.png)

![Generated label 0](images/generated_label0.png)

## Lancer le notebook

Ouvrir `Brosset_TP_2_3_Conditional_WGAN_GP.ipynb` dans [Google Colab](https://colab.research.google.com/) avec un **GPU**. Le dataset se télécharge via l'API Kaggle (un fichier `kaggle.json` est nécessaire).
