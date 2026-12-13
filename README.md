# 🤟 SignWave AI — Reconnaissance de la Langue des Signes Américaine (ASL)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Landmarker-teal.svg)](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
[![OpenCV](https://img.shields.io/badge/OpenCV-temps%20réel-green.svg)](https://opencv.org/)

> **Projet de Vision par Ordinateur & Deep Learning**
> **Module :** Computer Vision (INFO-CV401)

SignWave AI lit l'alphabet de la langue des signes américaine (ASL) à la webcam ou sur une image et
l'écrit sous forme de texte. Le système reconnaît les **36 configurations statiques** de la main
(lettres A–Z et chiffres 0–9) et les épelle lettre par lettre en direct.

**Précision : 94,9 %** sur des signeurs jamais vus pendant l'entraînement.

**Nouveau : mode révision du Coran.** Avec l'alphabet arabe des signes, une personne sourde épelle
une sourate lettre par lettre ; l'application suit le verset et signale les lettres fausses,
oubliées ou en trop ([détails](#-mode-révision-du-coran-alphabet-arabe)). Un mode continu permet aussi
d'épeler [sans s'arrêter sur chaque lettre](#-mode-continu--épeler-sans-sarrêter).

**Présentation du projet :** [en français](SignWaveAI_Presentation_FR.md) · [in English](SignWaveAI_Presentation.md)

---

## 🏛 Pipeline

```text
 Webcam / image
      │
      ▼
 MediaPipe Hand Landmarker ── 21 points 3D de la main
      │
      ├──► Points normalisés (poignet = origine, taille de la paume = 1)
      │    + 210 distances entre articulations ──► MLP ────────────┐
      │                                                           ├─► moyenne des probabilités ─► lettre
      └──► Recadrage 224 × 224 centré sur la main ──► CNN ────────┘   (ConvNeXt-Tiny, transfer learning ImageNet)
                                                                              │
                                                                              ▼
                                                  Lissage temporel + maintien 0,8 s ─► texte épelé
                                                                              │
                                                                              ▼
                                                  Modèle de grammaire (gloses ASL ─► phrase anglaise)
```

- **Modèle de points (MLP)** : invariant au fond, à la couleur de peau et à l'éclairage.
- **Modèle image (CNN)** : voit ce que les points ratent (contact des doigts, position du pouce).
- **Ensemble** : moyenne simple des deux, avec un poids de 0,5 fixé à l'avance (non réglé sur le test).

---

## 📊 Résultats

Le découpage est fait **par signeur**. Les personnes du test (Surrey n°5, le signeur « office »,
la main Massey n°5) n'ont jamais été vues à l'entraînement.

| Modèle | Test (signeurs inconnus) |
|---|---|
| Random Forest (baseline classique) | 88,8 % |
| MLP sur les points | 90,1 % |
| CNN ConvNeXt-Tiny | 93,8 % |
| **Ensemble MLP + CNN** | **94,9 %** |

![Matrice de confusion](checkpoints/recognition/confusion_matrix_ensemble.png)

**Erreurs restantes.** La moitié (382 sur 742) concerne une seule lettre, le Q, presque toujours chez
Surrey 5 ; chez le signeur « office », le Q est bien lu dans 98 % des cas. S'y ajoutent des signes
identiques sur une image fixe (0/O, 2/V, 1/Z), que séparent les modes *lettres* et *chiffres* de la
démo. J et Z demandent un mouvement.

**Remarque.** 83 % du test provient d'un même signeur (Surrey 5). Les chiffres les plus
réalistes sont donc ceux du signeur « office » (88,8 %) et de la main Massey (89,3 %).

---

## 🚀 Lancer la démo webcam

```bash
git clone https://github.com/yassine-dev2004/computer-vision.git
cd computer-vision
python -m venv .venv
.venv\Scripts\activate                     # Linux/Mac : source .venv/bin/activate

# PyTorch avec GPU NVIDIA (sinon : pip install torch torchvision)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python -m recognition.live                 # ou double-clic sur SignWaveAI.bat (Windows)
```

Les modèles entraînés sont inclus dans `checkpoints/recognition/` et `models/` : aucun
entraînement n'est nécessaire.

| Touche | Action |
|---|---|
| *tenir un signe 0,8 s* | tape la lettre |
| *baisser la main* | fin du mot (espace automatique) |
| `M` | mode lettres / chiffres / tout |
| `ESPACE` / `RETOUR` / `C` | espace / effacer / tout effacer |
| `ENTRÉE` | envoie les mots au modèle de grammaire |
| `Q` / `ÉCHAP` | quitter |

**Options :**
- `--no-cnn` : modèle de points seul, assez rapide pour un PC sans GPU.
- `--camera 1` : utilise une autre webcam.
- `--hold 0.6` : réduit le temps de maintien nécessaire pour taper une lettre.

**Sur une image :**

```bash
python -m recognition.predict photo.jpg
```

---

## 📖 Mode révision du Coran (alphabet arabe)

Beaucoup de personnes sourdes apprennent le Coran en l'épelant avec l'alphabet manuel arabe
(*kitabah*). Ce mode sert d'**aide à la révision** : on choisit une sourate, on épelle les versets
devant la webcam, et l'application compare chaque lettre au texte attendu.

```bash
python -m arabic.quran --download              # texte du Coran, une seule fois
python -m arabic.live --surah 1                # Al-Fatiha depuis le premier verset
python -m arabic.live --surah 112 --verse 2    # Al-Ikhlas depuis le verset 2
SignWaveQuran.bat --surah 114                  # Windows
```

À l'écran, chaque mot du verset se colore : **vert** si toutes ses lettres sont justes, **rouge** si
une lettre est fausse ou oubliée, **orange** si la reconnaissance n'est pas sûre (il faut refaire
la lettre). Le mot en cours est détaillé lettre par lettre. Un verset est vérifié quand on a commencé
le suivant. Si l'on saute à un autre endroit de la sourate, l'application s'y replace seule.

| Touche | Action |
|---|---|
| *tenir une lettre 0,7 s* | la lettre est prise |
| `RETOUR` | annule la dernière lettre |
| `R` | recommence le verset |
| `N` / `P` | verset suivant / précédent |
| `H` | montre la lettre attendue (désactivé par défaut : c'est une révision) |
| `Q` / `ÉCHAP` | quitter |

### Comment ça marche

```text
 Webcam ─► même reconnaisseur (MLP points + CNN), 32 lettres arabes ─► lettre tenue 0,7 s
                                                                          │  (probabilités)
 Texte du Coran (imla'i, api.quran.com) ─► lettres attendues ────────────┤
                                                                          ▼
                                    Alignement (Needleman-Wunsch, coûts = −log probabilité)
                                    ─► juste / fausse / oubliée / en trop / incertaine
```

- **Le texte attendu.** Les voyelles (harakat) et les signes de lecture ne s'épellent pas et sont
  retirés. Les sièges de hamza que le modèle ne distingue pas encore sont acceptés comme leur lettre
  de base (أ إ آ ٱ → ا, ؤ → و, ى → ي) ; le hamza seul (ء) est facultatif.
- **L'alignement** est mis à jour à chaque lettre, sur le verset en cours et le suivant. Il gère les
  signes ال et لا (une seule configuration pour deux lettres) et les lettres doublées (الله).
- **Prudence.** Une lettre n'est déclarée fausse que si la lettre attendue est très improbable
  (< 5 %) **et** qu'une autre lettre a été signée clairement (≥ 60 %). Sinon, l'application demande
  de refaire la lettre : pour une aide à la révision, une fausse correction est pire qu'une erreur
  manquée.

### Résultats

**Reconnaissance des lettres** — 32 configurations, test sur **12 signeurs d'ArSL21L jamais vus** :

| Modèle | Test (signeurs inconnus) |
|---|---|
| Random Forest (baseline) | 93,3 % |
| MLP sur les points | 96,1 % |
| CNN ConvNeXt-Tiny | 96,9 % |
| **Ensemble MLP + CNN** | **97,4 %** (de 93 % à 100 % selon le signeur) |

![Matrice de confusion — lettres arabes](checkpoints/arabic/confusion_matrix_ensemble.png)

La principale confusion restante est ع → غ (même forme de main).

**Correcteur** — récitations simulées d'Al-Fatiha, Ya-Sin et des dernières sourates (17 585 lettres),
avec des erreurs injectées. Chaque lettre signée reçoit une vraie sortie du modèle sur un signeur de
test (`python -m arabic.simulate`) :

| Taux d'erreurs injectées | Fausses alertes / 100 lettres justes | Demandes de refaire / 100 | Erreurs détectées | Détectées ou « à refaire » |
|---|---|---|---|---|
| 0 % | 0,39 | 1,0 | – | – |
| 5 % | 0,45 | 1,0 | 90 % | 93 % |
| 10 % | 0,36 | 0,9 | 87 % | 91 % |

Presque toutes les fausses alertes viennent d'images que le modèle se trompe avec assurance
(ق lu ن, ذ/ز) ; elles diminueront avec plus de signeurs à l'entraînement, pas avec des seuils.

### Données

| Dataset | Contenu | Utilisation |
|---|---|---|
| [ArSL2018](https://data.mendeley.com/datasets/y7pckrw6z2/1) | 54 049 photos 64×64, ~40 personnes | entraînement (main trouvée sur 20 %) |
| [ArSL21L](https://data.mendeley.com/datasets/f63xhm286w/1) | 14 202 photos, 50 signeurs identifiés | entraînement, validation (8), **test (12)** |
| [ASLAD-190K](https://data.mendeley.com/datasets/2fgpn5dwgc) | 190 000 photos, 2 personnes | entraînement (1 200 par lettre) |
| [KArSL](https://hamzah-luqman.github.io/KArSL/) | vidéos Kinect, signes 32–70 = lettres | entraînement (images du milieu des vidéos, signeur 2) |
| [Quran.com API](https://api.quran.com) | texte imla'i et uthmani, 6 236 versets | texte attendu |

**Attention aux noms de classes.** ArSL2018 et ASLAD nomment les formes de main de la même façon,
mais ArSL21L inverse `ta`/`taa` et `ya`/`yaa`. Nous l'avons vérifié en entraînant sur un dataset et en
prédisant l'autre (80–99 % d'inversion dans les deux sens), puis sur les vidéos KArSL. Toutes les
classes sont donc converties en **lettres arabes** (`arabic/letters.py`) avant la fusion.

```bash
python -m arabic.quran --download                  # texte du Coran
python -m arabic.data --root CHEMIN/arabic         # manifest + découpage par signeur
python -m recognition.extract --manifest ~/datasets/arabic_cache/manifest.csv --out ~/datasets/arabic_cache --num-hands 2
python -m recognition.train_landmarks --cache ~/datasets/arabic_cache --out checkpoints/arabic
python -m recognition.train_cnn --cache ~/datasets/arabic_cache --out checkpoints/arabic
python -m recognition.evaluate --cache ~/datasets/arabic_cache --ckpt checkpoints/arabic
python -m arabic.simulate                          # évaluation du correcteur
```

### Limites et suite

- Les formes avec hamza (أ إ آ ؤ ء) et ى ont leurs propres signes, souvent avec un mouvement : ils
  demandent un modèle sur de courtes séquences vidéo (KArSL, signeurs 1 et 3 à intégrer).
- Les harakat ne sont pas encore vérifiés.
- Un visualiseur statique lettre par lettre complétera l'outil pour vérifier un passage.
- Le modèle est l'alphabet arabe unifié ; une variante de و (ArSL2018/ASLAD) est aussi acceptée.

---

## 🎞 Mode continu : épeler sans s'arrêter

Dans le mode précédent, chaque lettre doit être tenue immobile. Le mode continu lit une épellation
fluide : une lettre apparaît environ une demi-seconde après avoir été faite.

```bash
python -m arabic.live --surah 112 --continuous              # épellation fluide, premier modèle
python -m arabic.live --surah 112 --tilawah                 # récitation tilawah, modèle réentraîné
python -m arabic.live --surah 112 --tilawah --video moi.mp4 # vérifier une vidéo
```

En **tilawah** (norme indonésienne du Coran en langue des signes), on signe ce qui se prononce et le
bras dessine les voyelles.

- **Des mouvements générés.** Nous n'avons trouvé aucune vidéo d'alphabet arabe épelé à vitesse normale.
  `arabic/synth.py` fabrique donc les séquences : de vraies mains issues des photos, et un mouvement
  généré entre elles, avec les défauts du détecteur.
- **Le modèle.** Le MLP sur les points, figé, donne les probabilités des lettres à chaque image ; des
  convolutions 1D entraînées avec la perte CTC trouvent où chaque lettre commence et finit. Le
  correcteur est le même, avec un seuil plus strict.

**Test sur de vrais signeurs** : 48 vidéos de 2 signeurs (quranisyarat.org), jamais utilisées à
l'entraînement.

| Modèle | Taux d'erreur par lettre |
|---|---|
| Lettre par lettre, maintien très court | 23,5 % |
| Premier modèle continu (`--continuous`) | 35,7 % |
| **Modèle réentraîné + règle du pouce (`--tilawah`)** | **17,0 %** |

Le test est petit (deux personnes, deux sourates courtes), et le rythme du générateur a été réglé pour
couvrir celui de ces signeurs. Méthode, résultats complets et limites :
[partie 3 de la présentation](SignWaveAI_Presentation_FR.md#partie-3-pour-aller-plus-loin--épeler-sans-sarrêter).

```bash
python -m arabic.train_sequence                     # premier modèle continu (~30 min, RTX 4070 Laptop)
python -m arabic.train_sequence --style tilawah     # modèle tilawah
python -m arabic.continuous_eval                    # évaluation sur des séquences générées
```

---

## 🗂 Dataset

Le dataset `combine_asl` regroupe **141 689 photos en 36 classes**, fusionnées à partir de quatre
sources publiques :

- [Kaggle ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) : un signeur.
- ASL Fingerspelling de l'Université de Surrey : 5 signeurs.
- Un signeur photographié dans un bureau.
- Les chiffres de l'Université Massey : 5 mains.

Le dataset n'est pas versionné (3 Go). Pour réentraîner, placez-le dans un dossier contenant un
sous-dossier par classe, puis lancez :

```bash
python -m recognition.extract --dataset CHEMIN/combine_asl    # points + recadrages, ~20 min
python -m recognition.train_landmarks                         # MLP + Random Forest, ~5 min
python -m recognition.train_cnn --arch convnext_tiny          # CNN, ~45 min (RTX 4070 Laptop)
python -m recognition.evaluate                                # tableau + matrice de confusion
```

MediaPipe détecte une main dans 91,1 % des images. La phase d'extraction prend environ 20 min
sur 28 processus.

**Choix d'entraînement :**
- Un échantillonnage équilibré par classe **et** par signeur, pour que le signeur unique de
  Kaggle (la moitié des données) ne domine pas.
- Des augmentations : miroir (signeurs gauchers), rotation ±15°, couleurs.
- Le CNN est entraîné en bf16 avec AdamW et un cosine schedule. On garde la meilleure époque sur
  la validation.

---

## ✍️ Modèle de grammaire (`grammar/`)

L'ASL ne suit pas l'ordre des mots de l'anglais : le temps vient d'abord, le sujet avant le
commentaire, et il n'y a ni articles ni verbe « être ». Un petit Transformer encodeur-décodeur,
entraîné depuis zéro sur ASLG-PC12, traduit une suite de gloses en phrase anglaise. Les mots
épelés (`fs-NOM`) sont recopiés tels quels via des emplacements réservés.

```bash
python -m grammar.train                                    # télécharge ASLG-PC12 (Hugging Face)
python -m grammar.translate YESTERDAY fs-JOHN STORE GO     # -> Yesterday John went to the store.
```

*État : code prêt et testé sur des données jouets. L'entraînement complet reste à lancer. Une
fois `checkpoints/grammar/model.pt` présent, la démo webcam l'utilise automatiquement (touche
ENTRÉE).*

---

## 📂 Structure du dépôt

```text
computer-vision/
├── recognition/                 # reconnaissance des signes statiques
│   ├── extract.py               #   MediaPipe sur un dataset ou un manifest -> points + recadrages
│   ├── features.py              #   normalisation des points, distances, MLP
│   ├── train_landmarks.py       #   entraînement du MLP (+ baseline Random Forest)
│   ├── train_cnn.py             #   transfer learning ConvNeXt-Tiny / EfficientNet / MobileNet
│   ├── evaluate.py              #   comparaison et matrice de confusion
│   ├── predict.py               #   SignRecognizer : pipeline complet sur une image
│   └── live.py                  #   démo webcam
├── arabic/                      # mode révision du Coran (alphabet arabe)
│   ├── letters.py               #   alphabet + correspondance des noms de classes par dataset
│   ├── data.py                  #   manifest des 4 datasets + découpage par signeur
│   ├── quran.py                 #   texte du Coran -> lettres à épeler
│   ├── corrector.py             #   alignement et verdicts (juste / fausse / oubliée / en trop)
│   ├── session.py               #   suivi verset par verset, replacement, annulation
│   ├── live.py                  #   application webcam
│   ├── simulate.py              #   évaluation du correcteur sur des récitations simulées
│   ├── synth.py                 #   mouvements générés à partir de vraies mains (« virtualisation »)
│   ├── sequence.py              #   modèle continu (CTC) et lecture en direct
│   ├── train_sequence.py        #   entraînement du modèle continu
│   ├── continuous_eval.py       #   évaluation du mode continu
│   ├── tilawah.py               #   texte uthmani -> signes prononcés (norme indonésienne)
│   └── tilawah_live.py          #   lecture d'une récitation tilawah
├── grammar/                     # gloses ASL -> anglais (Transformer)
├── checkpoints/recognition/     # modèles entraînés + métriques (ASL)
├── checkpoints/arabic/          # modèles entraînés + métriques (lettres arabes, correcteur, mode continu)
├── models/hand_landmarker.task  # modèle MediaPipe
├── docs/                        # notes du projet (Word)
├── SignWaveAI_Presentation_FR.md  # présentation du projet (version anglaise : SignWaveAI_Presentation.md)
├── presentation_figures/        # images de la présentation
├── SignWaveAI.bat               # lanceur Windows de la démo ASL
├── SignWaveQuran.bat            # lanceur Windows du mode Coran
├── requirements.txt
│
├── demo/                        # premier prototype (SignNet, scripts step1-4, dashboard)
├── DATASET/                     # 900 images du premier prototype
└── presentation_signwave_ai.html
```

Le premier prototype (`demo/`) utilise l'ancienne API `mp.solutions`. Celle-ci n'existe plus dans
les versions récentes de MediaPipe (≥ 0.10.30, Python 3.13). Le nouveau pipeline utilise l'API
Tasks.

---

## 👥 Auteurs

- **Yassine Mezghanni** ([yassine-dev2004](https://github.com/yassine-dev2004))
- **Ryan Trabelsi** ([RyanTrabelsi](https://github.com/RyanTrabelsi))
