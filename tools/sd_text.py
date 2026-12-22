"""The approved Hafs text (assets/mushaf/hafs-v22.txt, KFGQPC v22 marks) as the sounds a reciter makes,
in the romanised letters of the MMS forced-alignment model (uroman conventions: th dh kh gh sh, ' for hamza/ain).

Only for finding where each ayah is in a recording; the cut itself is always made in a measured silence.
- silent letters: U+0652 (always silent), U+06E0 (silent in wasl), a consonant with no mark before a shadda
  (lam shamsiyya, idgham), alef after tanween, alef wasla inside an ayah;
- tanween forms of this font: U+065E un, U+0657 an, U+0656 in (and the usual U+064B-D);
- ayah end in waqf: the last short vowel / tanween is not said (fathatan says a), ta marbuta says h;
- the disjoint letters at the head of 29 suras said by their names.
"""
import os, re

TEXT = os.environ['QURAN_TEXT']

CONS = {
    'ب': 'b', 'ت': 't', 'ث': 'th', 'ج': 'j', 'ح': 'h', 'خ': 'kh', 'د': 'd', 'ذ': 'dh', 'ر': 'r', 'ز': 'z',
    'س': 's', 'ش': 'sh', 'ص': 's', 'ض': 'd', 'ط': 't', 'ظ': 'z', 'ع': "'", 'غ': 'gh', 'ف': 'f', 'ق': 'q',
    'ك': 'k', 'ل': 'l', 'م': 'm', 'ن': 'n', 'ه': 'h', 'ء': "'", 'أ': "'", 'إ': "'", 'ؤ': "'", 'ئ': "'",
}
VOWEL = {'\u064e': 'a', '\u0650': 'i', '\u064f': 'u'}
TANWEEN = {'\u064b': 'an', '\u0657': 'an', '\u064d': 'in', '\u0656': 'in', '\u064c': 'un', '\u065e': 'un'}
SHADDA = '\u0651'
SILENT = {'\u0652', '\u06e0'}
SUKUN = '\u06e1'
SKIP = set('\u0653\u0640\u06d6\u06d7\u06d8\u06da\u06db\u06dc\u06de\u06e2\u06e4\u06e9\u06ea\u06ec\u06ed')
NAMES = {'ا': 'alif', 'ل': 'laam', 'م': 'miim', 'ص': 'saad', 'ر': 'raa', 'ك': 'kaaf', 'ه': 'haa', 'ي': 'yaa',
         'ع': "'ayn", 'ط': 'taa', 'س': 'siin', 'ح': 'haa', 'ق': 'qaaf', 'ن': 'nuun'}
# (sura, ayah) whose FIRST word is disjoint letters.
DISJOINT = {(s, 1) for s in (2, 3, 7, 10, 11, 12, 13, 14, 15, 19, 20, 26, 27, 28, 29, 30, 31, 32, 36, 38, 40, 41, 42, 43, 44, 45, 46, 50, 68)} | {(42, 2)}
MARKS = set(VOWEL) | set(TANWEEN) | {SHADDA, SUKUN, '\u0670', '\u0654', '\u0655', '\u06e5', '\u06e6', '\u06e7', '\u06e8'} | SILENT | SKIP


def load():
    lines = open(TEXT, encoding='utf8').read().rstrip('\n').split('\n')
    assert len(lines) == 6236
    return lines


def letters(word):
    """[(base, [marks])] for one word."""
    out = []
    for ch in word:
        if ch in MARKS and out:
            out[-1][1].append(ch)
        elif ch in MARKS:
            continue
        else:
            out.append((ch, []))
    return out


def disjoint(word):
    base = [c for c in word if c not in MARKS and c not in SKIP]
    return ''.join(NAMES[c] for c in base)


def say(ayah_text, key, waqf_end=True):
    """The ayah as MMS tokens (a string over a-z and ')."""
    words = ayah_text.split()
    toks = []
    for wi, w in enumerate(words):
        if wi == 0 and key in DISJOINT:
            toks.append(disjoint(w))
            continue
        L = letters(w)
        if not L:
            continue
        # the next letter (across the word gap) for the idgham rule
        nxt_word = letters(words[wi + 1]) if wi + 1 < len(words) else []
        s = []
        for i, (b, m) in enumerate(L):
            nx = L[i + 1] if i + 1 < len(L) else (nxt_word[0] if nxt_word else None)
            if any(x in SILENT for x in m):
                continue
            if b == 'ٱ':
                if wi == 0 and not toks:
                    s.append('a')
                continue
            prev = L[i - 1] if i else None
            if b in ('ا', 'ى'):
                if prev and any(x in TANWEEN for x in prev[1]):
                    continue  # the alef that carries fathatan
                v = [VOWEL[x] for x in m if x in VOWEL]
                s.append('a' + ''.join(v) if b == 'ا' or not v else 'y' + ''.join(v))
                continue
            if b == 'و' or b == 'ي':
                own = [x for x in m if x in VOWEL or x in TANWEEN or x == SHADDA or x == SUKUN]
                if not own:
                    s.append('u' if b == 'و' else 'i')
                    continue
                cons = 'w' if b == 'و' else 'y'
            elif b == 'ة':
                cons = 't'
            elif b in CONS:
                cons = CONS[b]
            else:
                continue
            has = [x for x in m if x in VOWEL or x in TANWEEN or x == SHADDA or x == SUKUN or x in SILENT]
            if not has and nx is not None and SHADDA in nx[1] and b not in ('ة',):
                continue  # assimilated into the shadda that follows
            s.append(cons * (2 if SHADDA in m else 1))
            for x in m:
                if x in VOWEL:
                    s.append(VOWEL[x])
                elif x in TANWEEN:
                    s.append(TANWEEN[x])
                elif x == '\u0670':
                    s.append('a')
                elif x == '\u06e5':
                    s.append('u')
                elif x in ('\u06e6', '\u06e7'):
                    s.append('i')
                elif x == '\u06e8':
                    s.append('n')
                elif x in ('\u0654', '\u0655'):
                    s.append("'")
        toks.append(''.join(s))
    if waqf_end and toks:
        last = toks[-1]
        last = re.sub(r'(an)$', 'a', last)
        last = re.sub(r'(un|in)$', '', last)
        last = re.sub(r'([^aiu])[aiu]$', r'\1', last)
        if ayah_text.rstrip().rstrip('ۖۗۘۚۛۜ ').endswith('ة'):
            last = re.sub(r't$', 'h', last)
        toks[-1] = last
    return ''.join(toks)


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    L = load()
    S = [7, 286]
    for g, key in ((0, (1, 1)), (1, (1, 2)), (2, (1, 3)), (6, (1, 7)), (7, (2, 1)), (8, (2, 2)), (12, (2, 6))):
        print(key, L[g], '->', say(L[g], key))
    bad = set()
    for l in L:
        for c in l:
            if c not in MARKS and c not in SKIP and c not in CONS and c not in ' اىويةٱ':
                bad.add(c)
    print('unhandled', bad)


# ---- skeleton form: what the MMS model writes (uroman of unvowelled Arabic: no short vowels, the article as al)
SK = {
    'ب': 'b', 'ت': 't', 'ث': 'th', 'ج': 'j', 'ح': 'h', 'خ': 'kh', 'د': 'd', 'ذ': 'th', 'ر': 'r', 'ز': 'z',
    'س': 's', 'ش': 'sh', 'ص': 's', 'ض': 'd', 'ط': 't', 'ظ': 'z', 'ع': "'", 'غ': 'gh', 'ف': 'f', 'ق': 'q',
    'ك': 'k', 'ل': 'l', 'م': 'm', 'ن': 'n', 'ه': 'h', 'ء': "'", 'أ': 'a', 'إ': 'i', 'ؤ': 'w', 'ئ': 'y',
    'ا': 'a', 'ٱ': 'a', 'ى': 'a', 'و': 'w', 'ي': 'y', 'ة': 'h', 'آ': 'a',
}
SK_MARK = {'\u0670': 'a', '\u06e5': 'w', '\u06e6': 'y', '\u06e7': 'y', '\u06e8': 'n'}
SK_NAMES = {'ا': 'alf', 'ل': 'lam', 'م': 'mym', 'ص': 'sad', 'ر': 'ra', 'ك': 'kaf', 'ه': 'ha', 'ي': 'ya',
            'ع': "'yn", 'ط': 'ta', 'س': 'syn', 'ح': 'ha', 'ق': 'qaf', 'ن': 'nwn'}


def skeleton(ayah_text, key):
    out = []
    for wi, w in enumerate(ayah_text.split()):
        if wi == 0 and key in DISJOINT:
            out.append(''.join(SK_NAMES[c] for c in w if c not in MARKS and c not in SKIP))
            continue
        for b, m in letters(w):
            if any(x in SILENT for x in m):
                continue
            if b in SK:
                out.append(SK[b])
            for x in m:
                if x in SK_MARK:
                    out.append(SK_MARK[x])
    return ''.join(out)
