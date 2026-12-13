# SignWaveAI

**Lire l'alphabet des signes à la caméra, lettre par lettre**

Projet de Computer Vision · Ryan Trabelsi et Yassine Mezghanni · Cours de Haithem Ghazouani

---

## Le projet en une minute

SignWaveAI observe une main avec une simple webcam et dit quelle lettre elle signe. Deux applications reposent sur le même système de reconnaissance :

| | Alphabet | Ce que fait l'utilisateur | Lettres bien lues, sur des personnes jamais vues à l'entraînement |
|---|---|---|---|
| **Épellation en ASL** | 26 lettres et 10 chiffres (langue des signes américaine) | il épelle des mots, qui s'écrivent à l'écran | **94,9 %** |
| **Aide à la révision du Coran** | 32 formes de main arabes | il épelle une sourate de mémoire ; l'application signale les erreurs | **97,4 %** |

Les parties 1 et 2 suivent tout le chemin, de la photo d'une main jusqu'au verset vérifié **lettre par lettre**. La partie 3 est un prolongement : lire une personne qui épelle **sans s'arrêter** sur chaque lettre, grâce à un modèle entraîné sur des mouvements que nous avons générés nous-mêmes.

---

# Partie 1. De la photo d'une main à une lettre

## 1.1 Le pipeline

```text
 Image de la caméra
      │
      ▼
 Détecteur de main MediaPipe ──► 21 points de la main, en 3D
      │
      ├──► points normalisés + distances ────► Modèle A (MLP) ───────┐
      │                                                              ├──► moyenne ──► lettre
      └──► recadrage 224 × 224 de la main ───► Modèle B (ConvNeXt) ──┘
                                                                            │
                                            lissage + signe tenu immobile ──┴──► lettre écrite
```

Les sections suivantes expliquent chaque étape, dans l'ordre où l'image les traverse.

## 1.2 Les données, et le choix le plus important

Notre premier prototype était entraîné sur 900 images où le squelette de la main était déjà dessiné. Une image de webcam ne ressemble jamais à cela. Nous sommes donc repartis de `combine_asl` : **141 689 photos en 36 classes**, issues de quatre sources publiques.

| Source | Personnes | Contenu |
|---|---|---|
| Kaggle ASL Alphabet | 1 | lettres, environ la moitié des images |
| Université de Surrey | 5 | lettres |
| Photos prises dans un bureau | 1 | lettres |
| Université Massey | 5 mains | lettres, et tous les chiffres |

**Nous avons séparé les données par personne, et non par image.** Avec un découpage au hasard, des photos de la même main prises à quelques secondes d'intervalle se retrouvent à la fois dans l'entraînement et dans le test : le score mesure alors surtout la mémoire du modèle. Ici, les personnes du test n'apparaissent jamais à l'entraînement. Le score répond donc à la question qui compte pour une démonstration en direct : *est-ce que cela marche avec quelqu'un de nouveau ?*

| | Entraînement | Validation | Test |
|---|---|---|---|
| Mains | 102 905 | 11 499 | 14 680 |

## 1.3 Trouver la main

MediaPipe repère la main et renvoie **21 points** (poignet, articulations, bouts des doigts), en pixels et en mètres. À partir de ces points, nous découpons un carré de 224 × 224 centré sur la main, par transformation affine.

Une main est trouvée dans **91,1 %** des images. En cas d'échec, nous agrandissons l'image, nous ajoutons une bordure et nous réessayons, car le détecteur a du mal quand la main touche les bords.

![Du recadrage aux 21 points, puis à la main normalisée](presentation_figures/hand_to_points_fr.png)

*La même main, telle que chaque modèle la reçoit : le recadrage pour le CNN, les points normalisés pour le MLP.*

## 1.4 Modèle A : lire les points

**Normalisation.** Le poignet devient l'origine, et la distance entre le poignet et la base du majeur devient 1. La position de la main dans l'image et sa distance à la caméra ne comptent plus.

**Caractéristiques.** 336 nombres par main :
- les 21 points dans l'image (63 valeurs) et en mètres (63 valeurs) ;
- les **210 distances** entre toutes les paires de points.

Nous gardons volontairement l'orientation de la main : P et K, ou G et Q, ne diffèrent que par la façon dont elle est tournée.

**Réseau.** Un petit perceptron multicouche (512 → 512 → 256 → 36) avec BatchNorm, GELU et Dropout, soit environ 0,6 million de paramètres. L'entraînement prend à peu près une minute.

**Augmentation.** Les points sont inversés en miroir (pour les gauchers), tournés jusqu'à 15°, étirés et légèrement bruités.

*Point fort :* il est insensible au fond, à la couleur de peau et à l'éclairage, puisqu'il ne les voit jamais.

## 1.5 Modèle B : lire l'image

**Transfer learning.** Nous partons de ConvNeXt-Tiny, pré-entraîné sur ImageNet. Sa dernière couche est remplacée par nos 36 classes, puis tout le réseau est ajusté sur les recadrages de mains (environ 28 millions de paramètres, 45 minutes sur une RTX 4070 de portable).

**Échantillonnage équilibré.** Chaque classe est tirée aussi souvent que les autres et, dans une classe, chaque source aussi. Sans cela, la seule personne du jeu Kaggle dominerait, avec la moitié des images.

**Augmentation.** Léger recadrage, miroir, rotation, variations de couleur et quelques passages en niveaux de gris. Nous n'effaçons pas de zones au hasard, comme on le fait souvent : cacher un bout de doigt peut transformer une lettre en une autre.

*Point fort :* il voit ce que les points ratent, comme deux doigts qui se touchent ou la position exacte du pouce.

## 1.6 Les combiner, et le résultat

La réponse finale est la simple moyenne des probabilités des deux modèles. Le poids de 50/50 a été fixé à l'avance, sans réglage sur le test.

| Modèle | Précision sur des personnes jamais vues |
|---|---|
| Random Forest sur les mêmes 336 caractéristiques (référence classique) | 88,8 % |
| Modèle A : points | 90,1 % |
| Modèle B : image | 93,8 % |
| **Moyenne de A et B** | **94,9 %** |

La moyenne fait mieux que chaque modèle seul, car ils ne se trompent pas sur les mêmes images.

![Matrice de confusion, ASL](presentation_figures/confusion_asl_fr.png)

**D'où viennent les erreurs ?**
- **La moitié (382 sur 742) concerne une seule lettre, le Q, presque toujours chez une même personne du test.** Son Q est lu comme une main fermée (E, S, M ou N). Chez la personne photographiée au bureau, la même lettre est bien lue dans 98 % des cas.
- Certains signes sont identiques sur une image fixe : 0 et O, 2 et V, 1 et le début du Z. C'est pourquoi la démo propose un mode *lettres* et un mode *chiffres*.
- J et Z se dessinent avec un mouvement, qu'une seule photo ne peut pas montrer.

**Comment lire ces 94,9 %.** Une seule personne fournit 83 % des images de test. Sur les deux autres, la précision est de **88,8 %** et **89,3 %** : une estimation plus prudente pour un nouvel utilisateur.

## 1.7 De la prédiction à la lettre écrite

Une webcam donne environ 30 prédictions par seconde. Les écrire toutes donnerait « AAAAAABBB ». Trois règles transforment ce flux en texte :

1. **Lisser.** Chaque image est moyennée avec les précédentes : une image floue ne change rien.
2. **Tenir.** Une lettre est écrite quand elle reste en tête, avec au moins 60 % de confiance, pendant **0,8 s**.
3. **Relâcher.** La même lettre n'est pas réécrite tant que le signe n'a pas changé ou que la main n'est pas sortie de l'image.

Baisser la main pendant 1,5 s ajoute un espace. On obtient une épellation en direct, à la vitesse de la caméra sur le GPU d'un portable.

---

# Partie 2. Le Coran, lettre par lettre

## 2.1 L'idée

Beaucoup de personnes sourdes apprennent le Coran en l'épelant avec l'alphabet manuel arabe. SignWaveAI devient pour elles une **aide à la révision** : on choisit une sourate, on l'épelle de mémoire devant la caméra, et l'application compare chaque lettre au texte.

Pourquoi des lettres plutôt que des signes entiers ? Une application qui signe le *sens* d'un verset ne permet pas de vérifier une récitation mot à mot. Une épellation, elle, se compare exactement au texte.

Le système de reconnaissance est celui de la partie 1, réentraîné. Deux choses sont nouvelles : les **données arabes** et le **correcteur**.

## 2.2 Les données arabes, et un piège de noms

| Jeu de données | Contenu | Personnes | Main trouvée | Utilisation |
|---|---|---|---|---|
| ArSL2018 | 54 049 petites photos en niveaux de gris | environ 40 | 20 % | entraînement |
| ArSL21L | 14 202 photos | **50, identifiées** | 98 % | entraînement, validation (8 personnes), **test (12 personnes)** |
| ASLAD-190K | 190 000 photos, dont 1 200 par lettre utilisées | 2 | 82 % | entraînement |
| KArSL | vidéos de lettres, dont nous gardons des images du milieu | 1 | 100 % | entraînement |

Au total : 55 197 mains pour l'entraînement, 2 237 pour la validation et 3 371 pour le test.

**Le piège.** Les jeux de données ne donnent pas les mêmes noms aux mêmes formes de main. Nous l'avons découvert en entraînant un classifieur sur l'un et en le testant sur l'autre : ArSL21L inverse `ta` et `taa`, ainsi que `ya` et `yaa`. Les vidéos de KArSL ont permis de trancher. Fusionner les dossiers d'après leur nom aurait appris au modèle deux mains différentes pour ت et pour ي. Chaque classe est donc convertie en lettre arabe avant la fusion.

## 2.3 Résultats de la reconnaissance

| Modèle | Précision sur 12 personnes jamais vues |
|---|---|
| Random Forest (référence) | 93,3 % |
| Modèle A : points | 96,1 % |
| Modèle B : image | 96,9 % |
| **Moyenne de A et B** | **97,4 %** |

Selon la personne, le score va de 93 % à 100 %. La confusion la plus fréquente est ع lu comme غ.

![Matrice de confusion, lettres arabes](presentation_figures/confusion_arabe_fr.png)

## 2.4 Du texte aux lettres à épeler

Le texte du Coran est transformé en liste de lettres à signer :
- les voyelles brèves et les signes de récitation sont retirés, car ils ne s'épellent pas ;
- les lettres portant une hamza (أ إ آ ؤ) et le ى sont pour l'instant acceptés comme leur lettre de base, car beaucoup de leurs signes propres demandent un mouvement ;
- la hamza isolée (ء) est facultative.

Le Coran entier devient ainsi **330 709 lettres** ; Al-Fatiha en compte 143.

## 2.5 Le correcteur

Comparer deux lettres est facile. La difficulté est de savoir **à quelle** lettre du verset se trouve l'utilisateur, alors qu'il peut en oublier une, en ajouter une ou se tromper. Si une lettre est oubliée, une comparaison naïve déclare fausse toute la suite.

**L'alignement.** Nous utilisons l'alignement de séquences, la méthode qui sert à comparer des brins d'ADN (Needleman-Wunsch). Elle cherche la façon la moins coûteuse de faire correspondre les lettres signées et les lettres attendues :

| Événement | Coût |
|---|---|
| le signe correspond à une lettre attendue | −log(probabilité donnée à cette lettre par le modèle) |
| une lettre attendue a été oubliée | fixe |
| un signe a été fait en trop | fixe |

Le correcteur reçoit les probabilités des 32 formes de main, et pas seulement la lettre gagnante. Une reconnaissance hésitante pèse donc moins qu'une reconnaissance sûre.

**Le verdict.** Chaque lettre reçoit ensuite l'un de ces verdicts :

| Verdict | Condition |
|---|---|
| juste | la lettre attendue est en tête, ou garde au moins 25 % |
| **fausse** | la lettre attendue est sous 5 % **et** une autre dépasse 60 % |
| à refaire | tous les cas intermédiaires |
| oubliée | des lettres suivantes ont été signées, mais pas celle-ci |

**La règle qui guide tout : une fausse correction est pire qu'une erreur manquée.** Quand on révise, il faut pouvoir se fier aux lettres en rouge. Dans le doute, l'application demande donc de refaire la lettre au lieu de la déclarer fausse.

Le correcteur gère aussi ال et لا faits en un seul signe, les lettres doublées, et l'utilisateur qui saute à un autre endroit de la sourate : l'application retrouve sa position et continue de le suivre.

## 2.6 Le correcteur est-il fiable ?

Nous avons simulé des récitations de sept sourates, dont Al-Fatiha et Ya-Sin (17 585 lettres), en y ajoutant volontairement des erreurs : lettres fausses, oubliées ou en trop. Chaque lettre signée utilise une **vraie réponse de notre modèle sur une personne jamais vue**. Ses erreurs réelles sont donc prises en compte.

| Erreurs ajoutées | Fausses alertes pour 100 lettres justes | « À refaire » pour 100 | Erreurs détectées | Détectées ou « à refaire » |
|---|---|---|---|---|
| aucune | 0,39 | 1,0 | – | – |
| 5 % | 0,45 | 1,0 | 90 % | 93 % |
| 10 % | 0,36 | 0,9 | 87 % | 91 % |

Cela représente environ **une fausse alerte toutes les 250 lettres**, avec près de neuf erreurs sur dix détectées.

## 2.7 L'application

![L'application de révision en mode lettre par lettre](presentation_figures/quran_app_letter_mode.png)

*Le verset 112:1, passé dans l'application avec des photos de mains d'une personne du test. Une erreur est volontaire : ج à la place de ح. L'application met le mot أحد en rouge et explique pourquoi (« signed ج instead of ح » : ج signé au lieu de ح).*

Le verset se colore mot par mot : vert si c'est juste, rouge en cas d'erreur, orange s'il faut refaire une lettre, gris pour la suite. Une lettre est prise en compte après avoir été tenue 0,7 s (0,4 s dans la version pour téléphone ci-dessous).

**Sur téléphone.** Le mode lettre par lettre fonctionne aussi dans une application web, entièrement sur l'appareil : aucune image ne quitte le téléphone. Le CNN a été compressé en 8 bits (28 Mo) et donnait toujours les mêmes lettres en tête lors de nos vérifications. Le correcteur, réécrit pour le web, a donné le même résultat que l'original sur les 359 étapes comparées.

## 2.8 Limites du mode lettre par lettre

- Les lettres avec hamza qui se signent avec un mouvement ne sont pas reconnues en tant que telles.
- Les voyelles brèves ne sont pas vérifiées.
- Le correcteur a été évalué par simulation ; un véritable essai avec des utilisateurs sourds reste à faire.
- **Chaque lettre doit être tenue immobile.** Une personne qui connaît la sourate épelle plusieurs lettres par seconde, et s'arrêter sur chacune est fatigant. C'est cette limite qui mène à la partie 3.

---

# Partie 3. Pour aller plus loin : épeler sans s'arrêter

## 3.1 Pourquoi c'est un autre problème

Dans une épellation fluide, une lettre ne dure parfois que quelques images et la main bouge presque tout le temps. En passant d'une lettre à l'autre, elle prend des formes qui ressemblent à d'autres lettres.

Un modèle pourrait l'apprendre à partir de vidéos de personnes épelant l'arabe en continu. **Nous n'avons trouvé aucun jeu de données de ce type**, seulement des photos de mains tenant une lettre. Nous avons donc généré ce qui manquait : le mouvement.

## 3.2 La virtualisation : créer le mouvement

Notre modèle travaille déjà sur 21 points : inutile, donc, de produire des vidéos réalistes. Il suffit de **faire bouger 21 points de façon réaliste**.

![Mouvement généré entre deux vraies mains](presentation_figures/virtualisation_strip_fr.png)

*De ل à ه. Les mains aux deux extrémités viennent de vraies photos d'une même personne ; les cinq du milieu sont générées.*

1. **De vraies mains comme poses clés.** Pour chaque lettre d'un passage, nous prenons une vraie main dans les jeux de photos, de la même personne quand c'est possible.
2. **Des transitions générées.** Chaque os tourne d'une pose à la suivante, puis la main est reconstruite à partir du poignet. Les doigts se plient au lieu de rétrécir en chemin, ce qui arriverait si les points glissaient simplement en ligne droite.
3. **Un rythme humain.** Le mouvement démarre lentement, accélère puis ralentit, selon la courbe dite *minimum jerk*, utilisée pour décrire les mouvements du bras humain.
4. **Des habitudes humaines.** Une vitesse de 1,2 à 5 lettres par seconde, des lettres pas tout à fait formées, des pauses entre les mots, un rebond sur les lettres doublées, des signeurs gauchers.
5. **Les défauts du détecteur.** Des points qui tremblent, des images où la main est perdue, une main qui entre dans le champ et en sort.

Les images entre deux lettres portent l'étiquette « entre deux lettres ». Le modèle apprend ainsi à quoi ressemble une transition, au lieu de la prendre pour une lettre.

**Éviter l'autocorrection.** Un modèle entraîné uniquement sur des versets parfaits apprendrait le Coran par cœur : il « lirait » la bonne lettre même quand la main en fait une autre. Beaucoup de passages d'entraînement contiennent donc des erreurs, 15 % des séquences sont des lettres au hasard, et l'étiquette est toujours **ce que la main a fait**, jamais ce que dit le texte.

Les séquences sont générées pendant l'entraînement : le modèle ne voit jamais deux fois la même. Comme dans les parties 1 et 2, l'entraînement, la validation et le test utilisent les mains de personnes différentes.

## 3.3 Le modèle continu

Il fonctionne en deux étages, comme la reconnaissance vocale, qui passe des sons aux mots :

```text
 21 points par image ──► Modèle A de la partie 2, figé ──► 32 probabilités de lettre ──┐
                                                                                       ├──► modèle temporel ──► lettres
 vitesse du poignet, variation de taille de la main, main visible ou non ──────────────┘
```

- **À quoi ressemble la main**, image par image : c'est le modèle de points de la partie 2, inchangé.
- **Comment elle évolue dans le temps** : six couches de convolutions 1D, qui voient environ 1,9 s à la fois, décident pour chaque image s'il s'agit de telle lettre ou d'un passage entre deux lettres.

Il est entraîné avec la **perte CTC**, elle aussi issue de la reconnaissance vocale. Elle n'a besoin que de l'ordre des lettres et trouve seule où chacune commence et finit. Le modèle complet compte 2,2 millions de paramètres.

**Une leçon de l'entraînement.** Au départ, les couches temporelles recevaient la description complète de la main. Elles ont fini par mémoriser les personnes de l'entraînement, et les erreurs de validation remontaient après 1 000 étapes. Ne leur donner que les probabilités des lettres a réglé le problème : elles ne peuvent plus reconnaître une main en particulier, seulement apprendre le rythme.

Chaque lettre trouvée passe ensuite dans le **même correcteur** que dans la partie 2, avec un seuil plus strict avant de dire « fausse » (85 % au lieu de 60 %). En direct, une lettre apparaît environ une demi-seconde après avoir été faite.

## 3.4 Résultats sur des séquences générées

Les séquences sont construites à partir des mains des 12 personnes du test. La mesure est le **taux d'erreur par lettre** : lettres fausses, oubliées ou ajoutées, divisées par le nombre de lettres signées.

| Vitesse (lettres par seconde) | Modèle lettre par lettre, avec un maintien très court | Modèle continu, en direct |
|---|---|---|
| 1,5 | 11,3 % | **4,3 %** |
| 2,5 | 9,8 % | **4,8 %** |
| 3,5 | 12,9 % | **5,5 %** |
| 4,5 | 14,9 % | **6,2 %** |

Avec le correcteur, entre 2 et 4 lettres par seconde, on compte environ **1 fausse alerte pour 100 lettres**, contre 8 environ avec le maintien court. De plus, 91 à 92 % des erreurs sont détectées ou signalées « à refaire ».

## 3.5 Le vrai test : des signeurs expérimentés

Des données générées peuvent flatter un modèle. Nous l'avons donc testé sur de vraies récitations : 73 vidéos de **trois signeurs sourds**, issues d'un jeu de données indonésien publié sur quranisyarat.org. Ces vidéos n'ont **jamais servi à l'entraînement**. Le signeur 1 a servi à choisir les réglages ; les signeurs 2 et 3 forment le test (48 vidéos, 588 signes).

Leur récitation diffère d'une simple épellation. Ils signent ce qui se *prononce*, et le bras dessine la voyelle pendant que la main garde sa forme. Notre modèle n'avait jamais vu une lettre tenue se déplacer dans l'image, et il ajoutait souvent des lettres : son taux d'erreur était de **35,7 %**.

**Nous avons élargi le générateur, sans entraîner le modèle sur ces vidéos.** Nous avons seulement mesuré le *rythme et les mouvements* des trois signeurs, puis étendu le générateur pour les couvrir tous avec une marge : lettres tenues plus longtemps, changements de lettre plus rapides, mouvements des voyelles, rotations du poignet. Le modèle a ensuite été réentraîné, uniquement sur des séquences générées.

| Sur les vrais signeurs 2 et 3 | Taux d'erreur par lettre | Fausses alertes pour 100 | « À refaire » pour 100 | Lettres fausses détectées | Détectées ou « à refaire » |
|---|---|---|---|---|---|
| Modèle lettre par lettre, maintien court | 23,5 % | 14,3 | 3,9 | 59 % | 73 % |
| Premier modèle continu | 35,7 % | 10,2 | 8,5 | 56 % | 82 % |
| Premier modèle + deux règles écrites à la main | 22,8 % | **1,6** | 7,5 | 15 % | 84 % |
| **Modèle réentraîné + une règle** | **17,0 %** | 3,9 | 5,4 | **66 %** | 84 % |

*Maintien court : 7 images, le meilleur réglage sur le signeur 1 (5 images auraient donné 20,1 % sur le test). Les erreurs sont simulées en changeant une lettre du texte attendu. Les règles : l'une distingue م de ي d'après la position du pouce et fusionne une lettre lue deux fois de suite ; l'autre, utilisée seulement avec le premier modèle, classe une lettre « à refaire » si les doigts bougeaient encore.*

**Ce que cela montre.**
- Le réentraînement sur des mouvements générés plus variés a fait passer le taux d'erreur sur de vrais signeurs de 35,7 % à 24,7 %. La règle du pouce l'a ensuite ramené à **17,0 %, moins de la moitié du point de départ**, sans entraînement sur la moindre vidéo réelle.
- Le modèle réentraîné est celui qui lit le mieux les lettres, mais il n'est pas meilleur partout. Le premier modèle, avec ses deux règles, donne moins de fausses alertes, surtout parce qu'il demande de refaire la lettre au lieu de nommer l'erreur. Sur un score unique réunissant fausses alertes, demandes de refaire et erreurs manquées, les deux sont pratiquement à égalité.

**Jusqu'où s'y fier ?** Le test est petit : deux personnes et deux sourates courtes. De plus, les plages du générateur ont été réglées d'après le rythme des trois signeurs. Les mains des deux signeurs du test sont donc nouvelles pour le modèle, mais leur rythme ne l'est pas tout à fait.

Le modèle réentraîné est disponible sur ordinateur (`python -m arabic.live --tilawah`) et dans l'application web, dans un second mode, « récitation continue », à côté du mode lettre par lettre.

## 3.6 Ce qui manque encore

- **Les formes de main.** Nos photos montrent l'alphabet arabe ; certaines lettres, comme و, se forment autrement dans la norme indonésienne.
- **Les mains vues de côté.** MediaPipe place mal les doigts cachés, et ce mode n'a pas de modèle d'image pour compenser.
- **Davantage de vraies récitations**, pour tester sur plus de personnes et plus de sourates.

---

# Conclusion

1. **De la photo à la lettre.** Deux modèles qui regardent la main différemment, l'un sa géométrie, l'autre son image, font mieux ensemble que séparément : 94,9 % en ASL et 97,4 % en arabe, sur des personnes jamais vues.
2. **De la lettre à un outil utile.** L'alignement et un verdict prudent font d'une reconnaissance imparfaite une aide à la révision, avec environ une fausse alerte toutes les 250 lettres.
3. **Des lettres au mouvement.** Quand les données n'existent pas, on peut en construire une partie : de vraies mains, un mouvement généré, et un test sur de vraies personnes pour voir jusqu'où cela tient.

## Liens avec le cours

| Séance | Où elle apparaît dans le projet |
|---|---|
| Image numérique, couleur | conversion BGR/RGB, niveaux de gris, variations de couleur contre les changements d'éclairage |
| Convolution, padding | bordures ajoutées pour aider le détecteur ; le CNN ; les convolutions 1D dans le temps (partie 3) |
| Transformations géométriques, points d'intérêt | recadrage affine de la main, 21 points clés, normalisation, rotations des os (partie 3) |
| Apprentissage automatique classique | 336 caractéristiques construites à la main, référence Random Forest, matrice de confusion, F1 |
| CNN | entraînement avec PyTorch, BatchNorm, Dropout, augmentation de données |
| Transfer learning, éthique | ConvNeXt pré-entraîné sur ImageNet ; découpage par personne et échantillonnage équilibré contre les biais ; aucun visage des participants n'est montré |

**Au-delà du cours :** la combinaison de modèles, l'alignement de séquences, la perte CTC et les données d'entraînement synthétiques.

## Lancer les démos

```bash
pip install -r requirements.txt
python -m arabic.quran --download                 # texte du Coran, une seule fois

python -m recognition.live                        # épellation en ASL (webcam)
python -m arabic.live --surah 112                 # Coran, lettre par lettre
python -m arabic.live --surah 112 --continuous    # Coran, sans s'arrêter (premier modèle continu)
python -m arabic.live --surah 112 --tilawah       # Coran, récitation tilawah (modèle réentraîné)
python -m arabic.synth --verse 112:1 --demo demo.mp4    # voir une récitation générée (demande les données préparées)
```

Code : [github.com/yassine-dev2004/computer-vision](https://github.com/yassine-dev2004/computer-vision)

**Sources des données :** combine_asl (Kaggle ASL Alphabet, Université de Surrey, Université Massey, photos de bureau) · [ArSL2018](https://data.mendeley.com/datasets/y7pckrw6z2/1) · [ArSL21L](https://data.mendeley.com/datasets/f63xhm286w/1) · [ASLAD-190K](https://data.mendeley.com/datasets/2fgpn5dwgc) · [KArSL](https://hamzah-luqman.github.io/KArSL/) · texte du Coran : [api.quran.com](https://api.quran.com) · vraies récitations : quranisyarat.org (test uniquement)
