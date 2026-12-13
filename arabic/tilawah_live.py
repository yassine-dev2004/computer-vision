"""Reading a tilawah recitation live (arabic.live --tilawah): the continuous model retrained on
tilawah-style synthetic sequences, one handshape rule on top, and the expected signs of each verse.

Used by arabic.live; on fluent signers never seen in training (quranisyarat.org, signers 2 and 3)
this setting misreads 17.0% of the signs.
"""
import numpy as np

from .quran import QURAN_DIR, Quran, Slot, strip_marks
from .sequence import ContinuousSpeller, Segment, transcribe
from .tilawah import tilawah_signs, uthmani

CHECKPOINT = "spelling_tcn_tilawah.pt"
# Thumb tip to index knuckle / palm length that separates م (thumb folded) from ي (thumb out): the
# value where both are misplaced equally often on the Arabic TRAINING photos. No real video was used.
THUMB_THETA = 0.502596


def thumb_out(world):
    """(..., 21, 3) -> thumb tip to index knuckle distance, in palm lengths."""
    palm = np.linalg.norm(world[..., 9, :] - world[..., 0, :], axis=-1) + 1e-9
    return np.linalg.norm(world[..., 4, :] - world[..., 5, :], axis=-1) / palm


def merge_same_label(segments):
    """The same letter found twice in a row: one letter (the corrector forgives a doubled letter)."""
    out = []
    for g in segments:
        if out and out[-1].label == g.label:
            a = out[-1]
            n1, n2 = a.end - a.start + 1, g.end - g.start + 1
            out[-1] = Segment(a.label, a.start, g.end, (a.probs * n1 + g.probs * n2) / (n1 + n2))
        else:
            out.append(g)
    return out


def thumb_rule(segments, world, present, classes, theta=THUMB_THETA):
    """When the model hesitates between م and ي (both in its top 2), the thumb decides."""
    mim, ya = classes.index("م"), classes.index("ي")
    out = []
    for g in segments:
        frames = [t for t in range(g.start, g.end + 1) if present[t]]
        p = g.probs.copy()
        if frames and {mim, ya} <= set(np.argsort(p)[-2:]):
            pick = ya if np.median(thumb_out(world[frames])) >= theta else mim
            p[[mim, ya]] = 0
            p[pick] = 1 - p.sum()
        out.append(Segment(int(np.argmax(p)), g.start, g.end, p))
    return merge_same_label(out)


class TilawahSpeller(ContinuousSpeller):
    """ContinuousSpeller with the thumb rule; `classes` are the recognizer's."""

    def __init__(self, model, classes, device="cpu", **options):
        super().__init__(model, device, **options)
        self.classes = list(classes)

    def _read(self, image, world, present, static):
        return thumb_rule(transcribe(self.model, image, world, present, self.device, static), world, present,
                          self.classes)


class TilawahQuran(Quran):
    """The Quran as it is signed in tilawah: what is pronounced, one sign per letter. Every hamza is
    drawn by the index finger, which the recognizer reads as ا."""

    def __init__(self, folder=QURAN_DIR):
        super().__init__(folder)
        self.uthmani = uthmani(folder)

    def slots(self, verse_keys):
        return [Slot(s.letter, frozenset({"ا" if s.letter == "ء" else s.letter}), False, key, s.word)
                for key in verse_keys for s in tilawah_signs(self.uthmani[key])]

    def words(self, verse_key):
        # alif wasla as a plain alif, marks removed: what the app can draw
        return [strip_marks(w.replace("ٱ", "ا")) for w in self.uthmani[verse_key].split()]
