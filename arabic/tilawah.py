"""What a signer signs in the tilawah method of the Indonesian Quran sign standard (Kemenag 2022,
"Pedoman Membaca Mushaf Al-Qur'an Isyarat", pp. 20-39), from the Uthmani text.

    python -m arabic.tilawah 1 112          # signs of Al-Fatihah and Al-Ikhlas

Only what is pronounced is signed, one sign per letter, and every sign carries its vowel as a
movement of the hand (the handshape stays, the arm moves):

  fathah   straight, right to left          kasrah   straight, top to bottom
  dammah   curved, downwards, right to left sukun    no movement
  long vowel (alif / ya / waw of prolongation, dagger alif): the same movement over 2 beats,
  4 beats with a madd sign; shaddah: palm turned inwards, then the wrist turns outwards once.

Letters that are not pronounced are not signed: alif wasla inside a recitation, the article's lam
before a "sun" letter, the letters of prolongation, letters marked silent. Nun sakin and tanwin
follow the tajwid rules (idgham: the next letter, iqlab: mim). Every hamza is one sign (the index
finger draws ء). At the end of a verse (waqf) the last vowel is not signed.

Checked against the gloss of the quranisyarat.org dataset (3 signers): same number of signs on all
11 verses of Al-Fatihah and Al-Ikhlas.
"""
import argparse
import json
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .quran import QURAN_DIR

FATHA, DAMMA, KASRA, SUKUN, SHADDA = "َ", "ُ", "ِ", "ْ", "ّ"
TANWIN = {"ً": "a", "ٌ": "u", "ٍ": "i"}
DAGGER_ALIF, SMALL_WAW, SMALL_YA, MADDAH = "ٰ", "ۥ", "ۦ", "ٓ"
SILENT = "۟"                    # small high rounded zero: letter not pronounced
SMALL_MEEM = {"ۢ", "ۭ"}    # iqlab
HAMZA = {"ء", "أ", "إ", "ؤ", "ئ"}
IDGHAM = set("ينمولر")
MARKS = {DAGGER_ALIF, SILENT, SMALL_WAW, SMALL_YA, MADDAH, "ٔ", "ٕ", "ـ"} | SMALL_MEEM


@dataclass(frozen=True)
class Sign:
    letter: str        # handshape (recognizer class; hamza is "ء")
    word: int          # word index in the recitation
    vowel: str = ""    # "a", "i", "u" or "" (sukun / no movement)
    beats: int = 1     # 1, 2 (long vowel) or 4 (madd)
    shaddah: bool = False


def units(text):
    """[(letter, marks, word index)] for every base letter of the text."""
    out = []
    for w, word in enumerate(text.split()):
        for ch in word:
            if unicodedata.combining(ch) or ch in MARKS or "ۖ" <= ch <= "ۭ":
                if out and out[-1][2] == w:
                    out[-1][1].add(ch)
            else:
                out.append((ch, set(), w))
    return out


def vowel(marks):
    for m, v in ((FATHA, "a"), (DAMMA, "u"), (KASRA, "i")):
        if m in marks:
            return v
    for m, v in TANWIN.items():
        if m in marks:
            return v
    return ""


def _is_mad(unit, prev):
    """Is `unit` a letter of prolongation after `prev` (same word)? Then it is not signed."""
    ch, marks, w = unit
    if prev is None or prev[2] != w or vowel(marks) or SUKUN in marks or SHADDA in marks:
        return False
    pv = vowel(prev[1])
    return (ch in "اى" and pv == "a") or (ch == "ي" and pv == "i") or (ch == "و" and pv == "u")


def tilawah_signs(text, start=True, stop=True):
    """Signs for `text` (one recitation unit). `start`: the recitation starts at its first word (an
    initial alif wasla is then pronounced and signed). `stop`: it ends with a pause (last vowel dropped)."""
    u = units(text)
    out = []
    for i, (ch, marks, w) in enumerate(u):
        prev = u[i - 1] if i else None
        nxt = u[i + 1] if i + 1 < len(u) else None
        follow = next((x for x in u[i + 1:] if x[2] != w), None)  # first letter of the next word
        if SILENT in marks:
            continue
        if ch == "ٱ":
            if i == 0 and start:
                out.append(Sign("ا", w, "a" if nxt and nxt[0] == "ل" else "i"))
            continue
        if ch == "ل" and prev and prev[0] == "ٱ" and not vowel(marks) and SUKUN not in marks \
                and nxt and SHADDA in nxt[1]:
            continue  # lam shamsiyah (and the article of ٱللَّه)
        if _is_mad((ch, marks, w), prev):
            continue
        if ch == "ن" and not vowel(marks) and SHADDA not in marks and nxt and nxt[2] != w:
            if marks & SMALL_MEEM:
                out.append(Sign("م", w))  # iqlab
            elif nxt[0] in "لر":
                out.append(Sign(nxt[0], w))  # idgham without ghunna: the nun becomes the next letter
            elif nxt[0] not in IDGHAM:
                out.append(Sign("ن", w))
            continue
        v = vowel(marks)
        beats = 1
        tanwin = bool(set(TANWIN) & marks)  # the alif after a tanwin is silent, but the vowel stays short
        if v and not tanwin and (DAGGER_ALIF in marks or SMALL_WAW in marks or SMALL_YA in marks
                                 or (nxt is not None and _is_mad(nxt, (ch, marks, w)))):
            beats = 4 if (MADDAH in marks or (nxt is not None and MADDAH in nxt[1])) else 2
        if ch == "ل" and SHADDA in marks and v == "a" and nxt and nxt[0] == "ه" and nxt[2] == w \
                and prev and prev[2] == w and prev[0] in "ٱلا":
            beats = 2  # the name of God, Allāh: the lam is read long
        letter = "ء" if ch in HAMZA else {"ى": "ي"}.get(ch, ch)
        out.append(Sign(letter, w, v, beats, SHADDA in marks))
        if set(TANWIN) & marks and follow is not None:  # tanwin inside the verse: its n is signed
            if follow[0] in "لر":
                out.append(Sign(follow[0], w))
            elif follow[0] not in IDGHAM:
                out.append(Sign("م" if marks & SMALL_MEEM else "ن", w))
    if stop and out and out[-1].beats == 1:  # waqf: the last vowel is not signed
        last = out[-1]
        out[-1] = Sign(last.letter, last.word, "", 1, last.shaddah)
    return out


def uthmani(folder=QURAN_DIR):
    verses = json.loads((Path(folder) / "uthmani.json").read_text(encoding="utf-8"))["verses"]
    return {v["verse_key"]: v["text_uthmani"] for v in verses}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("surahs", nargs="+", type=int)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    text = uthmani()
    for key, t in text.items():
        if int(key.split(":")[0]) in args.surahs:
            signs = tilawah_signs(t)
            print(f"{key:7s} {len(signs):3d}  " + " ".join(
                s.letter + (s.vowel or "°") + ("ː" * (s.beats > 1)) + ("*" if s.shaddah else "") for s in signs))


if __name__ == "__main__":
    main()
