# SignWaveAI

**Reading sign-language spelling from a camera, letter by letter**

Computer Vision project · Ryan Trabelsi and Yassine Mezghanni · Course by Haithem Ghazouani

---

## The project in one minute

SignWaveAI watches a hand through an ordinary webcam and says which letter it is signing. Two applications are built on the same recognizer:

| | Alphabet | What the user does | Letters read correctly, on people never seen in training |
|---|---|---|---|
| **ASL speller** | 26 letters and 10 digits (American Sign Language) | spells words, which are typed on screen | **94.9 %** |
| **Quran revision aid** | 32 Arabic hand shapes | spells a surah from memory; the app points out mistakes | **97.4 %** |

Parts 1 and 2 follow the whole path from a photo of a hand to a verse checked **letter by letter**. Part 3 is an extension: reading someone who spells **without stopping** on each letter, with a model trained on movement we generated ourselves.

---

# Part 1. From a photo of a hand to a letter

## 1.1 The pipeline

```text
 Camera image
      │
      ▼
 MediaPipe hand detector ──► 21 points of the hand, in 3D
      │
      ├──► normalized points + distances ──► Model A (MLP) ────────┐
      │                                                            ├──► average ──► letter
      └──► 224 × 224 crop of the hand ─────► Model B (ConvNeXt) ───┘
                                                                          │
                                        smoothing + the sign held still ──┴──► typed letter
```

Each step is explained below in the order the image goes through it.

## 1.2 The data, and the choice that matters most

Our first prototype was trained on 900 images, with the hand skeleton already drawn on them. A webcam image never looks like that, so we started again with `combine_asl`: **141,689 photos in 36 classes**, merged from four public sources.

| Source | People | Content |
|---|---|---|
| Kaggle ASL Alphabet | 1 | letters, about half of all the images |
| University of Surrey | 5 | letters |
| Office photos | 1 | letters |
| Massey University | 5 hands | letters, and all the digits |

**We split the data by person, not by image.** With a random split, photos of the same hand taken seconds apart land in both training and test, and the score mostly measures memory. Here, the people in the test set appear nowhere in training. The score then answers the question that matters for a live demo: *does it work on someone new?*

| | Training | Validation | Test |
|---|---|---|---|
| Hands | 102,905 | 11,499 | 14,680 |

## 1.3 Finding the hand

MediaPipe finds the hand and returns **21 points** (wrist, joints, fingertips), both in pixels and in metres. From them we cut a square 224 × 224 crop centred on the hand, using an affine transform.

It finds a hand in **91.1 %** of the images. When it fails, we enlarge the image, add a border and try again, because the detector struggles when the hand touches the edges.

![From the crop to the 21 points to the normalized hand](presentation_figures/hand_to_points.png)

*The same hand as each model receives it: the crop for the CNN, the normalized points for the MLP.*

## 1.4 Model A: reading the points

**Normalization.** The wrist becomes the origin, and the distance from the wrist to the base of the middle finger becomes 1. Where the hand is in the picture, and how far from the camera, no longer matters.

**Features.** 336 numbers per hand:
- the 21 points in image space (63 values) and in metres (63 values);
- the **210 distances** between every pair of points.

We keep the orientation of the hand on purpose, because P and K, or G and Q, differ only by how the hand is turned.

**Network.** A small multilayer perceptron (512 → 512 → 256 → 36) with BatchNorm, GELU and Dropout, about 0.6 million parameters. It trains in about a minute.

**Augmentation.** The points are mirrored (for left-handed signers), rotated by up to 15°, stretched and slightly shaken.

*Strength:* it ignores background, skin colour and lighting, because it never sees them.

## 1.5 Model B: reading the image

**Transfer learning.** We take ConvNeXt-Tiny, pre-trained on ImageNet, replace its last layer with our 36 classes and fine-tune the whole network on the hand crops (about 28 million parameters, 45 minutes on a laptop RTX 4070).

**Balanced sampling.** Every class is drawn equally often, and within a class every source equally often. Otherwise the single Kaggle person, with half the images, would dominate.

**Augmentation.** Light cropping, flipping, rotation, colour changes and some grayscale. We do not erase random patches, as is often done: hiding one fingertip can turn one letter into another.

*Strength:* it sees what the points miss, such as fingers touching or where exactly the thumb rests.

## 1.6 Combining them, and the result

The final answer is the plain average of the two models' probabilities. The 50/50 weight was fixed in advance, not tuned on the test set.

| Model | Accuracy on unseen people |
|---|---|
| Random Forest on the same 336 features (classical baseline) | 88.8 % |
| Model A: points | 90.1 % |
| Model B: image | 93.8 % |
| **Average of A and B** | **94.9 %** |

The average beats both models, because they fail on different images.

![Confusion matrix, ASL](checkpoints/recognition/confusion_matrix_ensemble.png)

**Where the errors are.**
- **Half of them (382 of 742) are a single letter, Q, almost all from one test person**, whose Q is read as a closed hand (E, S, M or N). For the office signer, the same letter is read correctly 98 % of the time.
- Some signs are identical in a still picture: 0 and O, 2 and V, 1 and the start of Z. The demo has separate *letters* and *digits* modes for this reason.
- J and Z are drawn with a movement, which a single photo cannot show.

**How to read the 94.9 %.** One person provides 83 % of the test images. On the other two test signers the accuracy is **88.8 %** and **89.3 %**, a more cautious estimate for a new user.

## 1.7 From a prediction to a typed letter

A webcam gives about 30 predictions per second. Typing each one would write "AAAAAABBB". Three rules turn the stream into text:

1. **Smoothing.** Each frame is averaged with the previous ones, so one blurry frame changes nothing.
2. **Holding.** A letter is typed when it stays on top, with at least 60 % confidence, for **0.8 s**.
3. **Release.** The same letter is not typed again until the sign changes or the hand leaves.

Lowering the hand for 1.5 s adds a space. This gives a live speller that runs at the speed of the camera on a laptop GPU.

---

# Part 2. Letter by letter through the Quran

## 2.1 The idea

Many deaf people learn the Quran by spelling it with the Arabic finger alphabet. SignWaveAI becomes their **revision aid**: choose a surah, spell it from memory in front of the camera, and the app compares every letter with the text.

Why letters and not whole signs? Apps that sign the *meaning* of a verse cannot check a recitation word for word. Spelling can be compared exactly.

The recognizer is the one from Part 1, retrained. Two things are new: **Arabic data** and a **corrector**.

## 2.2 Arabic data, and a naming trap

| Dataset | Content | People | Hand found | Used for |
|---|---|---|---|---|
| ArSL2018 | 54,049 small grayscale photos | about 40 | 20 % | training |
| ArSL21L | 14,202 photos | **50, identified** | 98 % | training, validation (8 people), **test (12 people)** |
| ASLAD-190K | 190,000 photos, 1,200 per letter used | 2 | 82 % | training |
| KArSL | letter videos, middle frames used | 1 | 100 % | training |

In total: 55,197 hands for training, 2,237 for validation and 3,371 for the test.

**The trap.** The datasets do not use the same names for the same hand shapes. We found it by training a classifier on one dataset and testing it on another: ArSL21L swaps `ta` with `taa`, and `ya` with `yaa`. Videos from KArSL settled which shape is which letter. Merging the folders by name would have taught the model two different hands for ت and for ي. Every class is now converted to the Arabic letter itself before merging.

## 2.3 Recognition results

| Model | Accuracy on 12 unseen people |
|---|---|
| Random Forest (baseline) | 93.3 % |
| Model A: points | 96.1 % |
| Model B: image | 96.9 % |
| **Average of A and B** | **97.4 %** |

Depending on the person, the score goes from 93 % to 100 %. The most frequent confusion is ع read as غ.

![Confusion matrix, Arabic letters](checkpoints/arabic/confusion_matrix_ensemble.png)

## 2.4 From the text to the letters to spell

The Quran text is turned into the list of letters the user should sign:
- vowel marks and recitation marks are removed, since they are not spelled;
- letters carrying a hamza (أ إ آ ؤ) and the ى are accepted as their base letter for now, because many of their own signs need a movement;
- a hamza standing alone (ء) is optional.

The whole Quran becomes **330,709 letters**; Al-Fatihah alone has 143.

## 2.5 The corrector

The hard part is not comparing two letters. It is knowing **which** letter of the verse the user is on, when they may skip one, add one or sign one wrong. If one letter is skipped, a naive comparison marks everything after it as wrong.

**Alignment.** We use sequence alignment, the method that compares DNA strands (Needleman–Wunsch). It finds the cheapest way to match the signed letters to the expected ones:

| Event | Cost |
|---|---|
| the sign matches an expected letter | −log(probability the recognizer gave that letter) |
| an expected letter was skipped | fixed |
| an extra sign was made | fixed |

The corrector receives the probabilities of all 32 hand shapes, not only the winner. A hesitant recognizer therefore weighs less than a confident one.

**Verdict.** Each letter then gets one of these:

| Verdict | Condition |
|---|---|
| correct | the expected letter is on top, or keeps at least 25 % |
| **wrong** | the expected letter is below 5 % **and** another letter is above 60 % |
| please repeat | everything in between |
| missing | later letters were signed, but not this one |

**The guiding rule: a false correction is worse than a missed mistake.** Someone revising must be able to trust the red letters, so in doubt the app asks to repeat instead of accusing.

It also handles ال and لا made as one sign, doubled letters, and a user who jumps to another place in the surah: the app finds the new position and follows.

## 2.6 Does the corrector work?

We simulated recitations of seven surahs, including Al-Fatihah and Ya-Sin (17,585 letters), with mistakes added on purpose: wrong, skipped and extra letters. Every signed letter uses a **real output of our recognizer on an unseen person**, so its real errors are included.

| Mistakes added | False alarms per 100 correct letters | "Please repeat" per 100 | Mistakes caught | Caught or asked to repeat |
|---|---|---|---|---|
| none | 0.39 | 1.0 | – | – |
| 5 % | 0.45 | 1.0 | 90 % | 93 % |
| 10 % | 0.36 | 0.9 | 87 % | 91 % |

That is about **one false alarm every 250 letters**, with roughly nine mistakes in ten caught.

## 2.7 The application

![The Quran revision app in letter-by-letter mode](presentation_figures/quran_app_letter_mode.png)

*Verse 112:1, run through the app with hand photos of a test signer. One mistake was made on purpose: ج in place of ح. The app marks the word أحد in red and explains why.*

The verse is coloured word by word: green for correct, red for a mistake, amber for a letter to repeat, grey for what is still to come. A letter is taken after being held for 0.7 s (0.4 s in the phone version below).

**On a phone.** The letter mode also runs in a web app, entirely on the device: no image leaves the phone. The CNN was compressed to 8 bits (28 MB) and still gave the same top answers in our checks, and the rewritten corrector gave the same result as the original on all 359 steps we compared.

## 2.8 Limits of the letter-by-letter mode

- Hamza letters made with a movement are not recognized as such.
- Vowel marks are not checked.
- The corrector was measured by simulation; a proper trial with deaf users is still to be done.
- **Every letter must be held still.** Someone who knows the surah spells several letters per second, and stopping on each one is tiring. This limit leads to Part 3.

---

# Part 3. Going further: spelling without stopping

## 3.1 Why it is a different problem

In fluent spelling, a letter may last only a few frames and the hand is almost always moving. On the way from one letter to the next, it passes through shapes that look like other letters.

A model can learn this from videos of people spelling continuously in Arabic. **We found no such dataset**, only photos of hands holding a letter. So we generated the missing part: the movement.

## 3.2 Virtualisation: creating the movement

Our recognizer already works on 21 points, so there is no need to produce realistic video. It is enough to make **21 points move realistically**.

![Generated movement between two real hands](presentation_figures/virtualisation_strip.png)

*From ل to ه. The hands at both ends come from real photos of one person; the five in between are generated.*

1. **Real hands as key poses.** For each letter of a passage, we take a real hand from the photo datasets, from the same person whenever possible.
2. **Generated transitions.** Each bone rotates from one pose to the next, and the hand is rebuilt from the wrist outwards. Fingers bend instead of shrinking on the way, which is what happens if the points simply slide in a straight line.
3. **Human timing.** The movement starts slowly, speeds up and slows down again, following the *minimum-jerk* curve used to describe human arm movements.
4. **Human habits.** Speed from 1.2 to 5 letters per second, letters not fully formed, pauses between words, a bounce on doubled letters, left-handed signers.
5. **Detector faults.** Trembling points, frames where the hand is lost, a hand entering and leaving the picture.

The frames between letters are labelled "between letters", so the model learns what a transition looks like instead of mistaking it for a letter.

**Avoiding autocorrection.** A model trained only on perfect verses would learn the Quran by heart and "read" the right letter even when the hand made the wrong one. So many training passages contain mistakes, 15 % of the sequences are random letters, and the label is always **what the hand did**, never what the text says.

Sequences are generated during training, so the model never sees the same one twice. Training, validation and test use different people's hands, as in Parts 1 and 2.

## 3.3 The continuous model

It works in two stages, as speech recognition does with sounds and words:

```text
 21 points per frame ──► Model A from Part 2, frozen ──► 32 letter probabilities ──┐
                                                                                   ├──► temporal model ──► letters
 speed of the wrist, change of hand size, hand visible or not ─────────────────────┘
```

- **What the hand looks like**, frame by frame: the points model from Part 2, unchanged.
- **How it evolves over time**: six layers of 1-D convolutions that see about 1.9 s at once and decide, for each frame, "this letter" or "between two letters".

It is trained with the **CTC loss**, also from speech recognition. CTC only needs the order of the letters and works out by itself where each one starts and ends. The complete model has 2.2 million parameters.

**A lesson from training.** At first the temporal layers received the full description of the hand. They memorised the training people, and validation errors rose after 1,000 steps. Giving them only the letter probabilities solved it: they can no longer recognize individual hands, only learn timing.

Each letter found goes to the **same corrector** as in Part 2, with a stricter threshold before it says "wrong" (85 % instead of 60 %). Live, a letter appears about half a second after it is made.

## 3.4 Results on generated sequences

The sequences are built from the hands of the 12 test people. The measure is the **letter error rate**: letters wrong, missed or added, divided by the number of letters signed.

| Speed (letters per second) | Letter-by-letter model with a very short hold | Continuous model, live |
|---|---|---|
| 1.5 | 11.3 % | **4.3 %** |
| 2.5 | 9.8 % | **4.8 %** |
| 3.5 | 12.9 % | **5.5 %** |
| 4.5 | 14.9 % | **6.2 %** |

With the corrector, at 2 to 4 letters per second: about **1 false alarm per 100 letters**, against about 8 with the short hold, and 91 to 92 % of mistakes caught or sent back as "please repeat".

## 3.5 The real test: fluent signers

Generated data can flatter a model, so we tested it on real recitations: 73 videos of **three deaf signers** from an Indonesian dataset published on quranisyarat.org. These videos were **never used for training**. Signer 1 served to choose settings; signers 2 and 3 are the test (48 videos, 588 signs).

Their recitation differs from plain spelling. They sign what is *pronounced*, and the arm draws the vowel while the hand keeps its shape. Our model had never seen a held letter travel across the picture, and it often reported extra letters: its error rate was **35.7 %**.

**We widened the generator, without training on these videos.** We measured only the *tempo and movement* of the three signers, then extended the generated range to cover all of them with a margin: longer holds, faster changes of letter, vowel movements, wrist turns. Then we retrained on generated sequences only.

| On real signers 2 and 3 | Letter error rate | False alarms per 100 | "Please repeat" per 100 | Wrong letters caught | Caught or asked to repeat |
|---|---|---|---|---|---|
| Letter-by-letter model, short hold | 23.5 % | 14.3 | 3.9 | 59 % | 73 % |
| First continuous model | 35.7 % | 10.2 | 8.5 | 56 % | 82 % |
| First model + two hand-written rules | 22.8 % | **1.6** | 7.5 | 15 % | 84 % |
| **Retrained model + one rule** | **17.0 %** | 3.9 | 5.4 | **66 %** | 84 % |

*Short hold: 7 frames, the best setting on signer 1 (5 frames would have given 20.1 % on the test). Mistakes are simulated by changing one letter of the expected text. Rules: one tells م from ي by the position of the thumb and merges a letter read twice in a row; the other, used only with the first model, turns a letter into "please repeat" if the fingers were still moving.*

**What this shows.**
- Retraining on a wider range of generated movement brought the error rate on real signers from 35.7 % to 24.7 %, and the thumb rule brought it to **17.0 %, less than half the starting point**, without training on a single real video.
- The retrained model reads letters best, but it is not better on every count. The first model with its two rules raises fewer false alarms, mostly by asking to repeat instead of naming the mistake. On a single score combining false alarms, repeat requests and missed mistakes, the two are practically tied.

**How far to trust it.** The test is small: two people and two short surahs. The generator's ranges were also set from the tempo of all three signers, so the two test signers are new to the model as hands, but not entirely as rhythm.

The retrained model is available on the computer (`python -m arabic.live --tilawah`) and in the web app as a second mode, "continuous recitation", next to the letter-by-letter mode.

## 3.6 What is still missing

- **Hand shapes.** Our photos show the Arabic alphabet; some letters, such as و, are formed differently in the Indonesian standard.
- **Hands seen from the side.** MediaPipe misplaces hidden fingers, and this mode has no image model to compensate.
- **More real recordings**, to test on more people and more surahs.

---

# Conclusion

1. **From a photo to a letter.** Two models that look at the hand differently, one at its geometry and one at its image, do better together than apart: 94.9 % in ASL and 97.4 % in Arabic, on people they had never seen.
2. **From a letter to a useful tool.** Alignment and a cautious verdict turn an imperfect recognizer into a revision aid with about one false alarm every 250 letters.
3. **From letters to movement.** When the data does not exist, part of it can be built: real hands, generated movement, and a test on real people to see how far it holds.

## Links with the course

| Session | Where it appears in the project |
|---|---|
| Digital image, colour | BGR/RGB conversion, grayscale, colour augmentation against lighting changes |
| Convolution, padding | borders added to help the detector; the CNN; 1-D convolutions over time in Part 3 |
| Geometric transformations, keypoints | affine crop of the hand, 21 keypoints, normalization, rotations of the bones in Part 3 |
| Classical machine learning | 336 hand-made features, Random Forest baseline, confusion matrix, F1 |
| CNN | PyTorch training, BatchNorm, Dropout, data augmentation |
| Transfer learning, ethics | ConvNeXt pre-trained on ImageNet; split by person and balanced sampling against bias; no faces of dataset participants shown |

**Beyond the course:** combining models, sequence alignment, the CTC loss and synthetic training data.

## Running the demos

```bash
pip install -r requirements.txt
python -m arabic.quran --download                 # Quran text, once

python -m recognition.live                        # ASL speller (webcam)
python -m arabic.live --surah 112                 # Quran, letter by letter
python -m arabic.live --surah 112 --continuous    # Quran, without stopping (first continuous model)
python -m arabic.live --surah 112 --tilawah       # Quran, tilawah recitation (retrained model)
python -m arabic.synth --verse 112:1 --demo demo.mp4    # watch a generated recitation (needs the prepared datasets)
```

Code: [github.com/yassine-dev2004/computer-vision](https://github.com/yassine-dev2004/computer-vision)

**Data sources:** combine_asl (Kaggle ASL Alphabet, University of Surrey, Massey University, office photos) · [ArSL2018](https://data.mendeley.com/datasets/y7pckrw6z2/1) · [ArSL21L](https://data.mendeley.com/datasets/f63xhm286w/1) · [ASLAD-190K](https://data.mendeley.com/datasets/2fgpn5dwgc) · [KArSL](https://hamzah-luqman.github.io/KArSL/) · Quran text from [api.quran.com](https://api.quran.com) · real recitations from quranisyarat.org (test only)
