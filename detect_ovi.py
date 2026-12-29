#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ovi meter detector with phonetic rhyme scoring.

OVI METER (ओवी)
=================

Structure (per Wikipedia / Marathi prosody):
  - 4 padas; first 3 rhyme (A-A-A), 4th is shorter and does not (b)
  - Rhyme = antya-prasa on the ending sound, not just the final vowel


RHYME SCORE ALGORITHM
=====================
There is no established algorithm for Devanagari rhyme scoring using
Paninian phonological features.  This approach combines:
  - Indian grammatical tradition: Paninian Shiksha / Maaheshvara Sutras
    (place and manner classification of all phonemes)
  - Computational linguistics: feature-based phonological distance
    (similar in spirit to Levenshtein distance on IPA feature vectors,
    but using the Sanskrit categorical system instead)

1. SEGMENT DECOMPOSITION
   Each segment is split into all its words, each word into syllables via
   get_syllables_word(), and all syllables are flattened into one list.
   This allows rhyme patterns that span word boundaries (e.g. the last
   2 syllables across two words).

2. COMPARISON
   The flat syllable lists are reversed (end-first) and compared
   position-by-position with exponentially decaying weights: position i
   has weight decay^i (default decay=0.35 — strongly end-biased for
   antya-prasa).  Normalised over matched positions (zip length).

3. SYLLABLE SIMILARITY
   Each syllable is decomposed (via split_varna_word) into:
     onset consonant cluster + vowel
   Score = 0.7 * vowel_sim + 0.3 * best_onset_consonant_sim
   The "best onset consonant" is the maximum varna_similarity over all
   cross-cluster pairs — this handles:
     - reversed clusters: ह्म vs म्ह  → max finds ह्=ह् and म्=म्
     - semivowel intrusion: त्यु vs तु → max finds त्=त् (ignores य्)
     - open vs closed syllable: ई vs ही → neutral 0.5 for missing onset

4. VARNA SIMILARITY
   Each pair of varnas is compared using Paninian uccharana features:

   a. Vowel vs consonant -> 0.0 (not comparable for rhyme)

   b. Same base letter -> 1.0
      (0.95 if one has anusvara/chandrabindu and other is bare — line-final
       nasalization is metrical/euphonic in Marathi, e.g. 'ईं' vs 'ई')
      (0.85 for other ayogavaaha modifier mismatches, e.g. visarga)

   c. Different letters -> three-dimensional phonetic comparison:

      FOR VOWELS  (sthaana dominates):
        0.85 * sthaana_score + 0.15 * aabhyantara_score
        Key: long/short pairs (उ/ऊ, इ/ई, ए/ऐ, ओ/औ) share the same
        sthaana -> score 1.0 (treated as same rhyme class).

      FOR CONSONANTS (all three dimensions):
        0.40 * sthaana_score + 0.35 * aabhyantara_score + 0.25 * baahya_score
        Key: sibilants (श/ष/स) differ only in sthaana but share A_IVVT
        (ushma) and identical baahya -> score ~0.70.

5. STHAANA SIMILARITY
   Anatomical ordering: कण्ठ(K) -> तालु(T) -> मूर्धा(M) -> दन्त(D) -> ओष्ठ(O)
   adjacent=0.5, 2 apart=0.25, 3 apart=0.1, opposite=0.0
   Compound sthaanas (KT=ए/ऐ, KO=ओ/औ, DO=व) share 0.5 with components.
   S_N (nasika) scores 0.3 with all primary sthaanas (all nasals share it).

6. AABHYANTARA SIMILARITY
   sparsha <-> antahstha=0.3, antahstha <-> ushma=0.3, sparsha <-> ushma=0.1

7. BAAHYA SIMILARITY  (consonants only, axis-based)
   Two axes evaluated independently, then averaged:
     Voicing   (B_GH <-> B_AGH): voiced vs voiceless = 0.4
     Aspiration(B_AP <-> B_MP) : unaspirated vs aspirated = 0.7
   If both letters share the same pole (e.g. both voiceless), that axis
   contributes 1.0.  Sibilants (श/ष/स) are identical on both axes.

8. OVI DETECTION
   All 3 pairwise rhyme scores among the first 3 segments >= threshold
   (default OVI_THRESHOLD = 0.6).  The 4th segment is not checked.
   Result includes 'score' = min(s12, s23, s13) as overall confidence.

Created on Thu Apr 23 22:44:07 2026

@author: Hrishikesh Terdalkar
"""

import re
from sanskrit_text import (
    split_varna_word, get_syllables_word,
    STHAANA, AABHYANTARA, BAAHYA,
    AYOGAVAAHA_COMMON, HALANTA, is_laghu,
)

##############################################################################

OVI_THRESHOLD = 0.6    # minimum rhyme_score for Ovi classification
LENGTH_THRESHOLD = 0.8  # minimum length_score for Ovi classification (0.0 = gate off)

##############################################################################

# Phonetic similarity tables
# ----------------------------------------------------------------------------

_STHANA_SIM = {
    # Same
    ("S_K",  "S_K" ): 1.0, ("S_T",  "S_T" ): 1.0, ("S_M",  "S_M" ): 1.0,
    ("S_D",  "S_D" ): 1.0, ("S_O",  "S_O" ): 1.0, ("S_N",  "S_N" ): 1.0,
    ("S_KT", "S_KT"): 1.0, ("S_KO", "S_KO"): 1.0, ("S_DO", "S_DO"): 1.0,
    # Adjacent (1 step)
    ("S_K", "S_T"): 0.5, ("S_T", "S_M"): 0.5,
    ("S_M", "S_D"): 0.5, ("S_D", "S_O"): 0.5,
    # 2 steps
    ("S_K", "S_M"): 0.25, ("S_T", "S_D"): 0.25, ("S_M", "S_O"): 0.25,
    # 3 steps
    ("S_K", "S_D"): 0.1, ("S_T", "S_O"): 0.1,
    # Compound <-> base
    ("S_K",  "S_KT"): 0.5, ("S_T",  "S_KT"): 0.5, ("S_KT", "S_KO"): 0.25,
    ("S_K",  "S_KO"): 0.5, ("S_O",  "S_KO"): 0.5,
    ("S_D",  "S_DO"): 0.5, ("S_O",  "S_DO"): 0.5, ("S_KO", "S_DO"): 0.25,
    # S_N <-> primary sthaanas
    ("S_N", "S_K"): 0.3, ("S_N", "S_T"): 0.3, ("S_N", "S_M"): 0.3,
    ("S_N", "S_D"): 0.3, ("S_N", "S_O"): 0.3,
}

_AABHYANTARA_SIM = {
    ("A_SP",   "A_SP"  ): 1.0,
    ("A_ISP",  "A_ISP" ): 1.0,
    ("A_IVVT", "A_IVVT"): 1.0,
    ("A_VVT",  "A_VVT" ): 1.0,
    ("A_SVT",  "A_SVT" ): 1.0,
    ("A_SVT",  "A_VVT" ): 0.5,
    ("A_SP",   "A_ISP" ): 0.3,
    ("A_ISP",  "A_IVVT"): 0.3,
    ("A_SP",   "A_IVVT"): 0.1,
}

# Two independent axes; scored separately and averaged.
_BAAHYA_AXES = [("B_GH", "B_AGH"), ("B_AP", "B_MP")]
_BAAHYA_SIM  = {("B_AP", "B_MP"): 0.7, ("B_GH", "B_AGH"): 0.4}

_AYOGAVAAHA = set(AYOGAVAAHA_COMMON)
_NASALS = {'ं', 'ँ'}  # anusvara ं, chandrabindu ँ


##############################################################################
# Helpers
# ----------------------------------------------------------------------------

def _base(varna):
    v = varna
    while v and v[-1] in _AYOGAVAAHA:
        v = v[:-1]
    if v.endswith(HALANTA):
        v = v[:-1]
    return v or varna


def _is_consonant(varna):
    v = varna
    while v and v[-1] in _AYOGAVAAHA:
        v = v[:-1]
    return v.endswith(HALANTA)


def _sthaanas(letter):
    return [k for k, ls in STHAANA.items()    if letter in ls]

def _aabhyantaras(letter):
    return [k for k, ls in AABHYANTARA.items() if letter in ls]

def _baahyas(letter):
    return [k for k, ls in BAAHYA.items()     if letter in ls]


def _sim(table, a, b):
    return table.get((a, b), table.get((b, a), 0.0))


def _baahya_similarity(b1_list, b2_list):
    """Axis-wise baahya score: each axis evaluated independently, then averaged."""
    b1, b2 = set(b1_list), set(b2_list)
    scores = []
    for ax_pos, ax_neg in _BAAHYA_AXES:
        vals1 = b1 & {ax_pos, ax_neg}
        vals2 = b2 & {ax_pos, ax_neg}
        if not vals1 or not vals2:
            scores.append(1.0)  # neither participates in this axis
            continue
        if vals1 & vals2:  # same pole on this axis
            scores.append(1.0)
        else:
            scores.append(max(_sim(_BAAHYA_SIM, v1, v2) for v1 in vals1 for v2 in vals2))
    return sum(scores) / len(scores) if scores else 1.0


##############################################################################
# Core: varna-level similarity
# ----------------------------------------------------------------------------

def varna_similarity(v1, v2):
    """Phonetic similarity (0-1) between two varnas (technical=False output)."""
    c1, c2 = _is_consonant(v1), _is_consonant(v2)
    if c1 != c2:
        return 0.0

    b1, b2 = _base(v1), _base(v2)

    if b1 == b2:
        mod1, mod2 = v1[len(b1):], v2[len(b2):]
        if mod1 == mod2:
            return 1.0
        if {mod1, mod2} <= (_NASALS | {''}):  # nasal vs bare: metrical decoration
            return 0.95
        return 0.85

    s1, s2 = _sthaanas(b1), _sthaanas(b2)
    if not s1 or not s2:
        return 0.0

    sthana_score      = max(_sim(_STHANA_SIM, a, b) for a in s1 for b in s2)
    a1, a2            = _aabhyantaras(b1), _aabhyantaras(b2)
    aabhyantara_score = (max(_sim(_AABHYANTARA_SIM, a, b) for a in a1 for b in a2)
                         if a1 and a2 else 0.0)

    if not c1:  # vowel
        return 0.85 * sthana_score + 0.15 * aabhyantara_score

    baahya_score = _baahya_similarity(_baahyas(b1), _baahyas(b2))
    return 0.40 * sthana_score + 0.35 * aabhyantara_score + 0.25 * baahya_score


##############################################################################
# Rhyme score (syllable-based, cross-word)
# ----------------------------------------------------------------------------

def _syl_parts(syl):
    """Split a syllable string into (svara, vyanjana_cluster).

    Returns the last varna as the svara and the rest as the vyanjana cluster.
    split_varna_word with technical=False always ends with the svara for
    normal syllables.  Exception: a halanta-final syllable (pure vyanjana
    cluster, e.g. 'त्' in 'ईषत्') has no written svara but carries the
    inherent अ by Sanskrit phonology convention.
    """
    v = split_varna_word(syl, technical=False)
    if not v:
        return '', []
    if _is_consonant(v[-1]):
        return 'अ', v  # halanta-final: inherent 'a' as svara
    return v[-1], v[:-1]


def syllable_similarity(s1, s2):
    """Phonetic similarity (0-1) between two syllables for rhyme purposes.

    Svara match (weight 0.7) + best vyanjana match in clusters (0.3).
    Using best-match for vyanjana handles:
      - reversed clusters (ह्म vs म्ह) — max picks the matching pair
      - semivowel intrusion (त्यु vs तु) — max finds त्=त् ignoring य्
      - bare svara vs savyanjana (ई vs ही) — neutral 0.5
    """
    svara1, vya1 = _syl_parts(s1)
    svara2, vya2 = _syl_parts(s2)

    vowel_sim = varna_similarity(svara1, svara2) if svara1 and svara2 else 0.0

    if not vya1 and not vya2:
        cons_sim = 1.0  # both bare svaras
    elif not vya1 or not vya2:
        cons_sim = 0.5  # one has vyanjana, other doesn't — neutral
    else:
        cons_sim = max(varna_similarity(c1, c2) for c1 in vya1 for c2 in vya2)

    return 0.7 * vowel_sim + 0.3 * cons_sim


def _segment_syllables(segment):
    """Flat reversed syllable list from all words in a segment."""
    syllables = []
    for word in segment.split():
        syllables.extend(get_syllables_word(word))
    return list(reversed(syllables))


def _segment_varnas(segment):
    """Flat reversed varna list (kept for external callers)."""
    varnas = []
    for word in segment.split():
        varnas.extend(split_varna_word(word, technical=False))
    return list(reversed(varnas))


def rhyme_score(seg1, seg2, decay=0.35):
    """
    Rhyme similarity (0-1) between two segments.

    Compares reversed syllable sequences from all words in each segment,
    with exponentially decaying weights (default decay=0.35 strongly
    favours the final syllable — appropriate for antya-prasa).
    Normalised over matched positions (zip length) so short padas are
    not penalised.

    Each syllable pair is scored by syllable_similarity():
      0.7 * vowel_sim + 0.3 * best_onset_consonant_sim
    This handles reversed consonant clusters (ह्म/म्ह), semivowel
    intrusion (त्यु/तु), and open-vs-closed syllables (ई/ही).
    """
    s1 = _segment_syllables(seg1)
    s2 = _segment_syllables(seg2)

    score, weight_sum = 0.0, 0.0
    for i, (a, b) in enumerate(zip(s1, s2)):
        w = decay ** i
        weight_sum += w
        score += w * syllable_similarity(a, b)

    return round(score / weight_sum, 4) if weight_sum else 0.0


##############################################################################
# End-rhyme score (last two syllables) -- used for evaluation
# ----------------------------------------------------------------------------
# detect_ovi() below compares whole padas and was used to filter the dataset.
# It is left unchanged so that the dataset stays reproducible.
# The values here were set by hand with reference to the source verses.

END_RHYME_THRESHOLD = 0.85
END_SYLLABLE_WEIGHTS = (0.9, 0.1)   # last syllable, second-last syllable
END_VOWEL_WEIGHT = 0.8              # the consonant gets the remaining 0.2

# ळ is missing from the phonetic tables of sanskrit_text, so varna_similarity()
# scores it 0 against every other consonant. It is a voiced, unaspirated
# retroflex lateral, i.e. it has the same features as र in these tables.
_LLA, _LLA_FEATURES_OF = 'ळ', 'र'


def _end_consonant_similarity(c1, c2):
    if _base(c1) != _base(c2):
        c1 = c1.replace(_LLA, _LLA_FEATURES_OF)
        c2 = c2.replace(_LLA, _LLA_FEATURES_OF)
    return varna_similarity(c1, c2)


def _end_syllable_similarity(syl1, syl2):
    (v1, cons1), (v2, cons2) = _syl_parts(syl1), _syl_parts(syl2)
    vowel = varna_similarity(v1, v2) if v1 and v2 else 0.0
    if not cons1 and not cons2:
        cons = 1.0
    elif not cons1 or not cons2:
        cons = 0.5
    else:
        cons = max(_end_consonant_similarity(a, b)
                   for a in cons1 for b in cons2)
    return END_VOWEL_WEIGHT * vowel + (1 - END_VOWEL_WEIGHT) * cons


def end_rhyme_score(segments):
    """Lowest pairwise end-rhyme score (0-1) among padas 1-3.

    Compares the last two syllables, weighted by END_SYLLABLE_WEIGHTS.
    If a pada has a single syllable, only the last syllable is compared.
    """
    ends = [_segment_syllables(s)[:len(END_SYLLABLE_WEIGHTS)]
            for s in segments[:3]]
    if len(ends) < 3 or not all(ends):
        return 0.0

    scores = []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        parts = [(w, _end_syllable_similarity(a, b))
                 for w, a, b in zip(END_SYLLABLE_WEIGHTS, ends[i], ends[j])]
        scores.append(sum(w * s for w, s in parts) / sum(w for w, _ in parts))
    return round(min(scores), 4)


##############################################################################
# Length score (pada matra-count balance)
# ----------------------------------------------------------------------------

def _count_matras(segment):
    """Total matra count across all words in a segment.

    Each syllable is 1 (laghu) or 2 (guru) matras.
    Laghu: short svara with no following conjunct vyanjana (via is_laghu from sanskrit_text).
    Guru: long svara, anusvara/visarga, or short svara closed by a conjunct vyanjana.
    """
    syllables = []
    for word in segment.split():
        syllables.extend(get_syllables_word(word))
    total = 0
    for i, syl in enumerate(syllables):
        next_vyanjana = len(_syl_parts(syllables[i + 1])[1]) if i + 1 < len(syllables) else 0
        total += 1 if (is_laghu(syl) and next_vyanjana < 2) else 2
    return total


def length_score(segments, tolerance=4, penalty_per_matra=0.1):
    """
    Score (0-1) for matra-count balance across the first 3 padas.

    Within `tolerance` matras of the median: no penalty.
    Each matra beyond tolerance reduces the score by `penalty_per_matra`.
    Score is the minimum across all three padas (weakest-link).
    """
    counts = [_count_matras(s) for s in segments[:3]]
    median = sorted(counts)[1]
    score = 1.0
    for c in counts:
        excess = max(0, abs(c - median) - tolerance)
        score = min(score, max(0.0, 1.0 - excess * penalty_per_matra))
    return round(score, 4)


def _normalize_score(score, threshold):
    """Map score to [0, 1] with threshold anchored at 0.5.

    Below threshold: [0, threshold] → [0, 0.5]
    Above threshold: [threshold, 1] → [0.5, 1]
    """
    if score <= threshold:
        return 0.5 * score / threshold if threshold > 0 else 0.0
    return 0.5 + 0.5 * (score - threshold) / (1 - threshold) if threshold < 1 else 1.0


##############################################################################
# Ovi detection
# ----------------------------------------------------------------------------

def detect_ovi(
    text,
    threshold=OVI_THRESHOLD,
    decay=0.35,
    length_tolerance=4,
    length_penalty=0.05,
    length_threshold=LENGTH_THRESHOLD
):
    """
    Detect whether a Marathi verse follows the Ovi meter (A-A-A-b).

    Splits on pipe characters, Devanagari dandas, and newlines.
    Strips verse numbers (||२|| style) first.

    Parameters
    ----------
    threshold : float
        Minimum rhyme_score for Ovi classification.
    decay : float
        Exponential decay for rhyme_score positional weighting (end-bias).
    length_tolerance : int
        Syllable-count difference from the median allowed without penalty.
    length_penalty : float
        Score reduction per syllable beyond length_tolerance.
    length_threshold : float
        Minimum length_score for Ovi classification. Default 0.0 (gate off).
        Set higher (e.g. 0.7) for stricter pada-length enforcement.
    """
    clean = re.sub(r"[|।॥｜│]\s*[०-९0-9]+\s*[|।॥｜│]", "", text).strip()
    segments = [s.strip() for s in re.split(r"[|।॥｜│\n]+", clean) if s.strip()]

    if len(segments) != 4:
        return {
            "is_ovi": False,
            "rhyme_score": None,
            "length_score": None,
            "rhyme_confidence": None,
            "length_confidence": None,
            "confidence": None,
            "reason": f"Expected 4 segments, found {len(segments)}.",
            "segments": segments,
            "rhyme_scores": None,
            "matra_counts": None,
        }

    s12 = rhyme_score(segments[0], segments[1], decay=decay)
    s23 = rhyme_score(segments[1], segments[2], decay=decay)
    s13 = rhyme_score(segments[0], segments[2], decay=decay)

    r_score = round(min(s12, s23, s13), 4)
    l_score = length_score(
        segments,
        tolerance=length_tolerance,
        penalty_per_matra=length_penalty
    )
    first_three_rhyme = r_score >= threshold
    length_ok = l_score >= length_threshold
    is_ovi = first_three_rhyme and length_ok

    rhyme_confidence  = round(_normalize_score(r_score, threshold), 4)
    length_confidence = round(_normalize_score(l_score, length_threshold), 4)
    confidence        = round(min(rhyme_confidence, length_confidence), 4)

    return {
        "is_ovi": is_ovi,
        "rhyme_score": r_score,    # min pairwise rhyme score among first 3 segments
        "length_score": l_score,   # pada-length balance score among first 3 segments
        "rhyme_confidence": rhyme_confidence,   # rhyme_score normalized to [0,1], threshold=0.5
        "length_confidence": length_confidence, # length_score normalized to [0,1], threshold=0.5
        "confidence": confidence,               # min(rhyme_confidence, length_confidence)
        "reason": (
            "Matches Ovi structure."
            if is_ovi else
            "; ".join(filter(None, [
                f"Rhyme score {r_score} below threshold {threshold}." if not first_three_rhyme else "",
                f"Length score {l_score} below threshold {length_threshold}." if not length_ok else "",
            ]))
        ),
        "segments": segments,
        "last_words": [seg.split()[-1] for seg in segments],
        "rhyme_scores": {"1-2": s12, "2-3": s23, "1-3": s13},
        "matra_counts": [_count_matras(s) for s in segments],
        "threshold": threshold,
    }


##############################################################################
# Ovi evaluation: v1 (final vowel) and v2 (end rhyme)
# ----------------------------------------------------------------------------

_SHORT_VOWEL = {'आ': 'अ', 'ई': 'इ', 'ऊ': 'उ', 'ऐ': 'ए', 'औ': 'ओ'}


def _final_vowel(segment):
    """Final vowel of a pada, ignoring length and nasalization."""
    syllables = _segment_syllables(segment)
    if not syllables:
        return ''
    vowel = _base(_syl_parts(syllables[0])[0])
    return _SHORT_VOWEL.get(vowel, vowel)


def evaluate_ovi(text):
    """Evaluate a generated verse. Returns a dict with:

    structure : four padas, balanced lengths in padas 1-3 (same length check
                as detect_ovi), and pada 4 shorter than the mean of padas 1-3
    v1        : structure, and the same final vowel in padas 1-3
    v2        : structure, and end_rhyme_score >= END_RHYME_THRESHOLD
    end_rhyme_score : float, or None if there are not four padas
    """
    result = detect_ovi(text)
    segments = result["segments"]
    if len(segments) != 4:
        return {"structure": False, "v1": False, "v2": False,
                "end_rhyme_score": None}

    matras = result["matra_counts"]
    structure = (result["length_score"] >= LENGTH_THRESHOLD
                 and matras[3] < sum(matras[:3]) / 3)
    vowels = {_final_vowel(s) for s in segments[:3]}
    score = end_rhyme_score(segments)
    return {
        "structure": structure,
        "v1": structure and len(vowels) == 1 and '' not in vowels,
        "v2": structure and score >= END_RHYME_THRESHOLD,
        "end_rhyme_score": score,
    }


##############################################################################
# Demo
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    examples = [
        "देवा तूंचि गणेशु | सकलमति प्रकाशु | म्हणे निवृत्ति दासु | अवधारिजो जी ||२||",
        "मग रायातें म्हणे संजयो । तोचि अभिप्रावो अवधारिजो । कृष्ण सागंती जो । योगरुप ॥ १॥",
        "सहजें ब्रह्मरसाचें पारणें । केलें अर्जुनालागीं नारायणें । की तेचि अवसरी पाहुणे । पातलों आम्ही ॥ २॥",
    ]

    for text in examples:
        r = detect_ovi(text)
        print(f"Input : {text}")
        print(f"Result: {'Ovi ✓' if r['is_ovi'] else 'Not Ovi ✗'}   rhyme={r['rhyme_score']}  length={r['length_score']}  scores={r['rhyme_scores']}")
        print(f"Words : {r['last_words']}")
        print()
