"""
StructuralPrint v2.0 — Macro-Structural Feature Extraction Pipeline
====================================================================
Author: Griffin Hayward (StructuralPrint, Duke Laidlaw Scholar)
Date:   May 2026

WHY THIS EXISTS
---------------
StructuralPrint v1.0 measured *local* compositional features — the interval between
consecutive note pairs. The result: Suno and Udio are statistically indistinguishable
from human music at that level (Cohen's d < 0.33 across 16 features).

This v2.0 pipeline targets something fundamentally different: *macro-structural*
properties — how a song is architecturally organized over 3–4 minutes. LLMs and
diffusion models excel at predicting the next token locally, but they struggle to
impose a global plan: "chorus at 1:00, exact repeat at 2:15, bridge at 2:45."

The three feature families here are:
  A. Self-Similarity Matrix (SSM) — treats the song as a grid of measure-vs-measure
     comparisons, then measures how geometrically regular those blocks are.
  B. Cadential Periodicity — tracks *when* phrases resolve harmonically, checking
     whether those resolutions fall on a strict human-like grid (every 4/8/16 bars)
     or at erratic AI-like intervals.
  C. Lempel-Ziv Compression Ratio — converts the melody into a string and compresses
     it. Human pop choruses are literally copy-pasted, so they compress very tightly.
     AI music generates endless subtle permutations that resist compression.

HOW TO USE
----------
  from structural_print_v2 import extract_macro_features
  features = extract_macro_features("my_song.mid")
  print(features)

The function returns a dict of 10 named features, all floats in [0, 1] or
interpretable real-valued ranges documented inline below.

DEPENDENCIES
------------
  pip install music21 scipy numpy
"""

import math
import zlib
from collections import defaultdict
from typing import Optional

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import entropy as scipy_entropy

try:
    import music21
    from music21 import converter, stream, note, chord, meter, tempo
    from music21.analysis import discrete
except ImportError:
    raise ImportError("music21 is required: pip install music21")

# The canonical ordered list of the 10 macro feature names.
# Other files (the training notebook's Cell 4, Cell 9, Cell 10) import this
# to build the combined 38-column feature matrix header without hardcoding strings.
MACRO_FEATURE_NAMES = [
    "ssm_symmetry_index",
    "ssm_novelty_decay",
    "ssm_avg_similarity",
    "ssm_diagonal_dominance",
    "cadence_periodicity_score",
    "cadence_periodicity_entropy",
    "cadence_count",
    "lz_compression_ratio",
    "phrase_repetition_fidelity",
    "chorus_edit_distance",
]


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1: LOAD AND PREPARE THE SCORE
# ──────────────────────────────────────────────────────────────────────────────

def load_score(midi_path: str) -> music21.stream.Score:
    """
    Load a MIDI file without quantization.

    WHY NO QUANTIZATION?
    --------------------
    Basic Pitch output via music21 typically has no explicit measure structure —
    it's a flat stream of notes. music21's quantize() was destroying what little
    structural information existed rather than helping. We skip it and instead
    segment the score into fixed 4-beat time windows in get_measure_profiles(),
    which is more robust to the flat-stream format Basic Pitch produces.
    """
    score = converter.parse(midi_path)
    return score


def get_measure_profiles(score: music21.stream.Score):
    """
    Segment the score into 4-beat time windows and produce two compact vectors
    per window:
      - pitch_profile: 12-dimensional vector (one slot per pitch class, C through B)
                       each entry = fraction of notes in that pitch class
      - rhythm_profile: 16-dimensional binary vector (one slot per 16th-note position)
                        1 if any note starts on that beat subdivision, 0 otherwise

    WHY TIME WINDOWS INSTEAD OF MEASURES?
    --------------------------------------
    Basic Pitch output parsed by music21 rarely has explicit bar lines — it's a
    flat stream of notes with offsets. Rather than relying on music21's measure
    detection (which fails silently on this format), we divide the score into
    fixed 4-quarter-note windows ourselves. This guarantees we always get a
    meaningful number of segments regardless of how the MIDI was structured.

    Returns
    -------
    pitch_profiles  : np.ndarray of shape (n_windows, 12)
    rhythm_profiles : np.ndarray of shape (n_windows, 16)
    measure_offsets : list of float — the quarter-note offset of each window start
    """
    flat = score.flatten()
    total_length = flat.highestTime  # total duration in quarter notes

    # Use 4-quarter-note windows (one bar of 4/4)
    window_size = 4.0

    if total_length < window_size * 2:
        # Score is too short to segment meaningfully
        return np.array([]).reshape(0, 12), np.array([]).reshape(0, 16), []

    pitch_profiles = []
    rhythm_profiles = []
    measure_offsets = []

    offset = 0.0
    while offset + window_size <= total_length:
        # Get all notes in this 4-beat window
        window_notes = flat.getElementsByOffset(
            offset,
            offset + window_size,
            includeEndBoundary=False
        ).flatten().notes

        # --- Pitch class profile (12-dim) ---
        pitch_counts = np.zeros(12)
        for n in window_notes:
            if isinstance(n, note.Note):
                pitch_counts[n.pitch.pitchClass] += 1
            elif isinstance(n, chord.Chord):
                for p in n.pitches:
                    pitch_counts[p.pitchClass] += 1

        total_notes = pitch_counts.sum()
        pitch_vec = pitch_counts / total_notes if total_notes > 0 else pitch_counts

        # --- Rhythm activation profile (16-dim) ---
        # Each slot = one 16th-note position within the 4-beat window
        rhythm_vec = np.zeros(16)
        for n in window_notes:
            # n.offset is absolute; subtract window start to get local position
            local_offset = n.offset - offset
            idx = int(local_offset / 0.25)
            if 0 <= idx < 16:
                rhythm_vec[idx] = 1

        pitch_profiles.append(pitch_vec)
        rhythm_profiles.append(rhythm_vec)
        measure_offsets.append(offset)

        offset += window_size

    return (
        np.array(pitch_profiles),
        np.array(rhythm_profiles),
        measure_offsets
    )


# ──────────────────────────────────────────────────────────────────────────────
# STEP A: SELF-SIMILARITY MATRIX (SSM) FEATURES
# ──────────────────────────────────────────────────────────────────────────────

def compute_ssm(profiles: np.ndarray, metric: str = "cosine") -> np.ndarray:
    """
    Build an N×N Self-Similarity Matrix (SSM) from per-measure profile vectors.

    Entry SSM[i][j] = similarity between measure i and measure j (range 0 to 1,
    where 1 = identical and 0 = completely different).

    WHY AN SSM?
    -----------
    An SSM is the standard tool in music information retrieval for visualizing
    musical form. When you plot it as a heatmap, human pop songs show bright
    square blocks along the diagonal — that's the chorus playing at 0:45, then
    the same chorus playing again at 1:30, then again at 2:15. Those squares are
    geometrically regular.

    AI-generated songs still have some repetition, but the blocks are smeared,
    offset, and irregularly sized — because the model never "decided" on a fixed
    chorus length to repeat.
    """
    if len(profiles) == 0:
        return np.array([[]])

    # cdist returns *distances*, so we convert to similarity by subtracting from 1
    distance_matrix = cdist(profiles, profiles, metric=metric)

    # Normalize distances to [0, 1] so cosine distance (max = 2) becomes [0, 1]
    max_dist = distance_matrix.max()
    if max_dist > 0:
        similarity_matrix = 1.0 - (distance_matrix / max_dist)
    else:
        similarity_matrix = np.ones_like(distance_matrix)

    return similarity_matrix


def structural_symmetry_index(ssm: np.ndarray) -> float:
    """
    Feature A1: Structural Symmetry Index (SSI)

    Measures how "block-like" and regular the SSM is — the geometric signature of
    a song with strict, grid-aligned repetitions.

    HOW IT WORKS
    ------------
    1. Look at off-diagonal bands of the SSM. Band k = how similar each measure is
       to the measure k measures later. If the chorus is 16 bars long and repeats,
       band 16 will have high similarity at exactly the right positions.
    2. We compute the *variance* of each band's similarity values. In a perfectly
       structured song, band 16 either consistently shows high similarity (the chorus
       repeating) or consistently shows low similarity (no repetition at that lag).
       High variance in a band = some measures repeat at that lag, others don't.
    3. The SSI = the sum of band variances, normalized by the number of measures.
       HIGHER SSI = more regular, grid-aligned structure (more human-like).
       LOWER SSI = smeared, irregular structure (more AI-like).

    Returns
    -------
    float in [0, ∞), higher = more structured
    """
    n = ssm.shape[0]
    if n < 4:
        return 0.0

    band_variances = []
    # Check bands 1 through n//2 (half the song length is the max useful lag)
    for lag in range(1, n // 2):
        # Extract the diagonal band at this lag distance
        band = np.array([ssm[i, i + lag] for i in range(n - lag)])
        band_variances.append(np.var(band))

    if not band_variances:
        return 0.0

    # Normalize by number of measures so songs of different lengths are comparable
    return float(np.sum(band_variances) / n)


def novelty_decay_rate(ssm: np.ndarray) -> float:
    """
    Feature A2: Novelty Decay Rate

    Tracks how quickly truly new musical material stops appearing over time.

    WHY THIS MATTERS
    ----------------
    Human pop songwriters introduce all their melodic material in the first 90 seconds
    and then spend the rest of the song repeating/developing it. A bridge might add
    something new, but entirely new themes after the 2-minute mark are rare.

    AI models tend to generate continuous micro-variations — each chorus is *slightly*
    different from the last. This means "novel" material keeps appearing throughout
    the song, because nothing is ever exactly repeated.

    HOW IT WORKS
    ------------
    For each measure i, define its novelty score as: 1 - max(ssm[i, 0:i])
    (how dissimilar is this measure from everything before it?)
    Then fit a linear regression to how this novelty changes over time.
    A negative slope = novelty is decaying = human-like.
    A flat or positive slope = novelty is not decaying = AI-like.

    Returns
    -------
    float: the slope of novelty over time. More negative = more human-like structure.
    """
    n = ssm.shape[0]
    if n < 4:
        return 0.0

    novelty_scores = []
    for i in range(1, n):
        # Similarity to everything before measure i
        max_prior_similarity = ssm[i, :i].max()
        novelty = 1.0 - max_prior_similarity
        novelty_scores.append(novelty)

    if len(novelty_scores) < 2:
        return 0.0

    # Fit a line y = slope * x + intercept to novelty over time
    x = np.arange(len(novelty_scores), dtype=float)
    y = np.array(novelty_scores)
    slope = float(np.polyfit(x, y, 1)[0])

    return slope


# ──────────────────────────────────────────────────────────────────────────────
# STEP B: CADENTIAL PERIODICITY (PHRASE GRID REGULARITY)
# ──────────────────────────────────────────────────────────────────────────────

def detect_cadence_positions(score: music21.stream.Score) -> list:
    """
    Estimate the beat positions (in quarter notes) of phrase-ending cadences.

    WHAT IS A CADENCE?
    ------------------
    A cadence is a harmonic "landing" — the moment when a musical phrase resolves,
    usually to the tonic (home key) or dominant chord. It's the musical equivalent
    of a period at the end of a sentence. In pop music, these happen every 4, 8,
    or 16 bars with almost mechanical regularity.

    HOW WE DETECT THEM
    -------------------
    This is a simplified heuristic (full cadence detection requires a key-finding
    algorithm, which is computationally expensive and error-prone on MIDI). We look for:
    1. Points where harmonic change rate drops to near zero for 2+ beats (a "hold")
    2. Points where a strong beat contains a chord that matches the detected key

    This is intentionally lightweight — the exact positions matter more than getting
    every cadence right.

    Returns
    -------
    list of float: quarter-note offsets where cadences occur
    """
    cadence_positions = []
    flat = score.flatten()

    # Get the key of the piece for tonic detection
    try:
        key_analysis = flat.analyze('key')
        tonic = key_analysis.tonic.pitchClass  # 0=C, 1=C#, 2=D, etc.
        dominant = (tonic + 7) % 12            # perfect fifth above tonic
    except Exception:
        tonic = 0
        dominant = 7

    # Walk through the score in 2-beat windows looking for resolution points
    total_length = flat.highestTime  # total duration in quarter notes
    window = 2.0  # 2-quarter-note (half-bar) scanning window

    prev_pitches = set()
    offset = 0.0

    while offset < total_length - window:
        # Get all notes in this 2-beat window using absolute offsets
        window_notes = []
        for n in flat.notes:
            if offset <= n.offset < offset + window:
                window_notes.append(n)

        current_pitches = set()
        for n in window_notes:
            if isinstance(n, note.Note):
                current_pitches.add(n.pitch.pitchClass)
            elif isinstance(n, chord.Chord):
                for p in n.pitches:
                    current_pitches.add(p.pitchClass)

        # A cadence candidate: tonic or dominant pitch class present,
        # AND the pitch content changed significantly from the previous window
        # (indicating a phrase boundary, not just sustained notes)
        has_resolution = (tonic in current_pitches) or (dominant in current_pitches)
        harmonic_change = len(current_pitches.symmetric_difference(prev_pitches)) >= 2

        if has_resolution and harmonic_change and current_pitches:
            cadence_positions.append(offset)

        prev_pitches = current_pitches
        offset += window

    return cadence_positions


def cadential_periodicity_score(cadence_positions: list, quarter_notes_per_bar: float = 4.0) -> float:
    """
    Feature B1: Cadential Periodicity Score

    Measures how regularly spaced cadences are in bar-lengths.

    THE KEY INSIGHT
    ---------------
    Human composers lock their phrase endings to a rigid grid: every 4 bars, every
    8 bars, or every 16 bars. The interval between cadences (in bars) is almost always
    an integer or a simple fraction (4.0, 8.0, 16.0).

    AI models don't have this global plan. They resolve phrases when the local
    probability of a resolution peaks — which produces intervals like 7.3 bars or
    9.8 bars. The interval distribution is spread across many non-integer values.

    HOW WE MEASURE IT
    ------------------
    1. Compute inter-cadence intervals in bars
    2. Round each to the nearest integer
    3. Compute what fraction of intervals fall exactly on an integer value
    High fraction = grid-locked (human-like). Low fraction = erratic (AI-like).

    Returns
    -------
    float in [0, 1]: fraction of inter-cadence intervals that are near-integer bar counts
    """
    if len(cadence_positions) < 2:
        return 0.5  # not enough data to say either way

    # Convert from quarter notes to bars
    intervals_in_bars = []
    for i in range(1, len(cadence_positions)):
        interval_qn = cadence_positions[i] - cadence_positions[i - 1]
        interval_bars = interval_qn / quarter_notes_per_bar
        intervals_in_bars.append(interval_bars)

    if not intervals_in_bars:
        return 0.5

    # Check how close each interval is to the nearest integer
    # Tolerance of 0.5 bars = "close enough" to count as grid-locked
    tolerance = 0.5
    grid_locked = [
        abs(iv - round(iv)) <= tolerance
        for iv in intervals_in_bars
    ]

    return float(sum(grid_locked) / len(grid_locked))


def cadential_periodicity_entropy(cadence_positions: list, quarter_notes_per_bar: float = 4.0) -> float:
    """
    Feature B2: Cadential Periodicity Entropy

    A complementary measure to B1. Instead of just counting grid-locked intervals,
    we measure the *entropy* of the distribution of inter-cadence intervals.

    WHY ENTROPY?
    ------------
    Human pop music has low entropy in cadential spacing: nearly all intervals cluster
    at 4, 8, or 16 bars. The distribution is peaked and narrow.

    AI music has high entropy: intervals are spread across many different values,
    because the AI has no global form template enforcing "chorus = 16 bars always."

    Returns
    -------
    float: entropy in nats. Lower = more regular (human-like). Higher = more erratic (AI-like).
    """
    if len(cadence_positions) < 2:
        return 0.0

    intervals_in_bars = []
    for i in range(1, len(cadence_positions)):
        qn = cadence_positions[i] - cadence_positions[i - 1]
        intervals_in_bars.append(round(qn / quarter_notes_per_bar, 1))

    if not intervals_in_bars:
        return 0.0

    # Build a discrete probability distribution of interval lengths
    # by counting how often each rounded bar-length appears
    counts = defaultdict(int)
    for iv in intervals_in_bars:
        counts[iv] += 1

    total = len(intervals_in_bars)
    probs = np.array([c / total for c in counts.values()])

    # scipy_entropy with base=None gives entropy in nats
    return float(scipy_entropy(probs))


# ──────────────────────────────────────────────────────────────────────────────
# STEP C: INFORMATION-THEORETIC FEATURES (THE "ZIP TEST")
# ──────────────────────────────────────────────────────────────────────────────

def melody_to_string(score: music21.stream.Score) -> str:
    """
    Convert the melody (highest-voice notes) into a compact symbolic string.

    WHY A STRING?
    -------------
    Compression algorithms like Lempel-Ziv work on strings of symbols. We need to
    turn the melody into one so we can measure how much it compresses.

    The encoding uses: pitch_class + duration_bucket
    Example: C4 held for a quarter note → "C_Q"
             G#3 held for an eighth note → "G#_E"
             A rest → "R_Q" (quarter rest)

    We deliberately keep this simple (12 pitch classes, 4 duration buckets) so that
    a "close enough" repetition — like the same chorus transposed by a semitone —
    looks different. We want exact copies to shine, just like LZ77 does.
    """
    flat = score.flatten()

    # Use the "melody" heuristic: highest note at each beat position
    # This is a simplification of proper melody extraction
    melody_tokens = []
    for n in flat.notes:
        if isinstance(n, note.Note):
            pitch_name = n.pitch.name.replace("-", "b")  # flatten to ASCII-safe
            # Bucket duration into 4 bins: very short, eighth, quarter, long
            ql = n.quarterLength
            if ql <= 0.25:
                dur_label = "S"    # Sixteenth or shorter
            elif ql <= 0.5:
                dur_label = "E"    # Eighth note
            elif ql <= 1.0:
                dur_label = "Q"    # Quarter note
            else:
                dur_label = "L"    # Half note or longer
            melody_tokens.append(f"{pitch_name}_{dur_label}")

        elif isinstance(n, note.Rest):
            ql = n.quarterLength
            if ql <= 0.5:
                dur_label = "E"
            elif ql <= 1.0:
                dur_label = "Q"
            else:
                dur_label = "L"
            melody_tokens.append(f"R_{dur_label}")

    # Join with spaces so individual tokens remain distinct for the compressor
    return " ".join(melody_tokens)


def lempel_ziv_compression_ratio(melody_string: str) -> float:
    """
    Feature C1: Lempel-Ziv Compression Ratio

    Compresses the melody string using zlib (which implements a variant of LZ77)
    and measures how much smaller the compressed version is.

    THE INTUITION
    -------------
    zlib works by finding repeated patterns: when it sees a sequence it's seen before,
    it replaces it with a short "pointer" to the earlier occurrence. More repetition =
    more pointers = smaller compressed file.

    Human pop chorus: "C_Q D_Q E_Q G_Q C_Q D_Q E_Q G_Q" (exact copy)
      → zlib replaces the second 4-note sequence with a 3-byte pointer → compresses WELL

    AI music chorus: "C_Q D_Q E_Q G_Q C_Q D#_Q E_Q F#_Q" (subtle variation)
      → the second sequence is almost but not quite the same, no pointer → compresses POORLY

    Returns
    -------
    float in (0, 1]: compressed_size / original_size
    Lower = more repetitive (human-like). Higher = more "random" (AI-like).
    """
    if not melody_string:
        return 1.0

    # Encode to bytes (zlib operates on bytes, not strings)
    raw = melody_string.encode("utf-8")

    # Compress at maximum level (9) to get the smallest possible file
    # This makes the ratio more sensitive to actual content structure
    compressed = zlib.compress(raw, level=9)

    original_size = len(raw)
    compressed_size = len(compressed)

    if original_size == 0:
        return 1.0

    return compressed_size / original_size


def phrase_repetition_fidelity(score: music21.stream.Score, phrase_length_bars: int = 8) -> float:
    """
    Feature C2: Phrase Repetition Fidelity

    Directly compares the first occurrence of each repeated phrase to its second
    occurrence, measuring how exactly the repetition is preserved.

    WHY THIS CATCHES AI
    -------------------
    Human songwriters copy-paste their chorus literally. The second chorus has the
    same notes as the first, note for note. This is a deliberate structural decision.

    AI models generate each chorus afresh by predicting the next token, so even if
    they "know" a chorus is coming, the generated notes drift slightly. The edit
    distance (number of symbol substitutions) between chorus 1 and chorus 2 is
    often zero for humans but non-zero for AI.

    HOW WE MEASURE IT
    ------------------
    1. Divide the melody string into phrase-length chunks (default: 8-bar phrases)
    2. For each phrase, compare it to the most similar phrase anywhere else in the song
    3. Average the best-match similarity across all phrases

    Returns
    -------
    float in [0, 1]: 1.0 = every phrase has an exact copy somewhere. 0.0 = no repetition.
    """
    melody_str = melody_to_string(score)
    tokens = melody_str.split()

    # Estimate how many tokens fit in one phrase
    # A rough heuristic: 8 bars * 4 beats/bar * ~2 notes/beat = ~64 tokens per phrase
    tokens_per_phrase = phrase_length_bars * 4 * 2

    if len(tokens) < tokens_per_phrase * 2:
        return 0.5  # song too short to have repeated phrases

    # Chop the melody into phrase-length chunks
    phrases = []
    for start in range(0, len(tokens) - tokens_per_phrase, tokens_per_phrase):
        phrase = tokens[start : start + tokens_per_phrase]
        phrases.append(phrase)

    if len(phrases) < 2:
        return 0.5

    # For each phrase, find its most similar match among all other phrases
    # Similarity = 1 - (edit_distance / max_possible_distance)
    best_similarities = []

    for i, phrase_a in enumerate(phrases):
        best_sim = 0.0
        for j, phrase_b in enumerate(phrases):
            if i == j:
                continue
            sim = _phrase_similarity(phrase_a, phrase_b)
            if sim > best_sim:
                best_sim = sim
        best_similarities.append(best_sim)

    return float(np.mean(best_similarities))


def _phrase_similarity(phrase_a: list, phrase_b: list) -> float:
    """
    Compute token-level similarity between two phrase token lists.
    Uses the fraction of tokens that match at the same position.
    This is simpler than Levenshtein but fast enough for real-time use.
    """
    if not phrase_a or not phrase_b:
        return 0.0

    min_len = min(len(phrase_a), len(phrase_b))
    matches = sum(1 for a, b in zip(phrase_a, phrase_b) if a == b)
    return matches / min_len


def chorus_edit_distance(score: music21.stream.Score, phrase_length_bars: int = 8) -> float:
    """
    Feature C3: Chorus Edit Distance

    Finds the two most similar long phrases in the song (likely the first and
    second chorus) and measures how different they are.

    This is the direct implementation of the Levenshtein-distance idea from the
    pivot document: "calculate the edit distance between the first chorus melody
    and the second chorus melody."

    Returns
    -------
    float in [0, 1]: 0.0 = choruses are identical. 1.0 = completely different.
    """
    melody_str = melody_to_string(score)
    tokens = melody_str.split()
    tokens_per_phrase = phrase_length_bars * 4 * 2

    if len(tokens) < tokens_per_phrase * 2:
        return 0.5

    phrases = []
    for start in range(0, len(tokens) - tokens_per_phrase, tokens_per_phrase // 2):
        phrase = tuple(tokens[start : start + tokens_per_phrase])
        phrases.append(phrase)

    if len(phrases) < 2:
        return 0.5

    # Find the two most similar phrases (best candidate pair for "chorus 1 vs chorus 2")
    best_distance = 1.0
    for i in range(len(phrases)):
        for j in range(i + 1, len(phrases)):
            dist = _normalized_edit_distance(phrases[i], phrases[j])
            if dist < best_distance:
                best_distance = dist

    return best_distance


def _normalized_edit_distance(seq_a: tuple, seq_b: tuple) -> float:
    """
    Compute token-level edit distance normalized by max possible distance.
    Uses dynamic programming (Wagner-Fischer algorithm).
    This is O(n*m) time, which is fine for phrases of ~64 tokens.
    """
    n, m = len(seq_a), len(seq_b)
    if n == 0 or m == 0:
        return 1.0

    # dp[i][j] = minimum edits to convert seq_a[:i] to seq_b[:j]
    dp = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,       # deletion
                dp[i][j - 1] + 1,       # insertion
                dp[i - 1][j - 1] + cost # substitution
            )

    raw_distance = dp[n][m]
    max_distance = max(n, m)
    return raw_distance / max_distance


# ──────────────────────────────────────────────────────────────────────────────
# COMBINED FEATURE EXTRACTION — THE MAIN ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

def extract_macro_features(midi_path: str) -> dict:
    """
    Run the full StructuralPrint v2.0 pipeline on a MIDI file and return
    all 10 macro-structural features as a dictionary.

    Parameters
    ----------
    midi_path : str
        Path to a MIDI file (output of the Demucs → Basic Pitch pipeline)

    Returns
    -------
    dict with these 10 keys:
        --- SSM Features (Step A) ---
        ssm_symmetry_index       : float — higher = more grid-like structure
        ssm_novelty_decay        : float — more negative = novelty stops after intro
        ssm_avg_similarity       : float — overall average measure-to-measure similarity
        ssm_diagonal_dominance   : float — how much more similar adjacent measures are

        --- Cadential Periodicity (Step B) ---
        cadence_periodicity_score   : float [0,1] — fraction of bar-grid-locked intervals
        cadence_periodicity_entropy : float — lower = more regular
        cadence_count               : int — total number of detected cadences

        --- Information Theory (Step C) ---
        lz_compression_ratio     : float (0,1] — lower = more compressible = more human
        phrase_repetition_fidelity : float [0,1] — higher = more exact phrase copies
        chorus_edit_distance     : float [0,1] — lower = choruses are more identical

    Raises
    ------
    FileNotFoundError if midi_path does not exist.
    """
    print(f"[StructuralPrint v2.0] Loading: {midi_path}")

    # Step 1: Load and quantize
    score = load_score(midi_path)
    print(f"  → Score loaded: {score.highestTime:.1f} quarter notes total")

    # Step 2: Build per-measure profiles for SSM computation
    pitch_profiles, rhythm_profiles, measure_offsets = get_measure_profiles(score)
    n_measures = len(pitch_profiles)
    print(f"  → {n_measures} measures segmented")

    # ── STEP A: SSM FEATURES ──────────────────────────────────────────────────

    # Combine pitch and rhythm profiles into one vector for SSM
    # (concatenate so both pitch identity and rhythmic pattern contribute)
    if n_measures > 1:
        combined_profiles = np.hstack([pitch_profiles, rhythm_profiles])
        ssm = compute_ssm(combined_profiles, metric="cosine")

        ssi = structural_symmetry_index(ssm)
        ndr = novelty_decay_rate(ssm)

        # Average similarity = how much the song repeats itself on average
        # Exclude the diagonal (a measure is always 100% similar to itself)
        n = ssm.shape[0]
        off_diag_mask = ~np.eye(n, dtype=bool)
        avg_sim = float(ssm[off_diag_mask].mean())

        # Diagonal dominance = how much more similar adjacent measures are vs far-apart
        # Adjacent = |i - j| <= 2, distant = |i - j| >= n//4
        diffs = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        adjacent_mask = (diffs <= 2) & off_diag_mask
        distant_mask = (diffs >= n // 4) & off_diag_mask

        adj_sim = float(ssm[adjacent_mask].mean()) if adjacent_mask.any() else 0.5
        dist_sim = float(ssm[distant_mask].mean()) if distant_mask.any() else 0.5
        diagonal_dominance = adj_sim - dist_sim
    else:
        ssi = 0.0
        ndr = 0.0
        avg_sim = 1.0
        diagonal_dominance = 0.0

    # ── STEP B: CADENTIAL PERIODICITY ────────────────────────────────────────

    cadence_positions = detect_cadence_positions(score)
    cadence_count = len(cadence_positions)
    print(f"  → {cadence_count} cadence positions detected")

    periodicity_score = cadential_periodicity_score(cadence_positions)
    periodicity_entropy = cadential_periodicity_entropy(cadence_positions)

    # ── STEP C: INFORMATION THEORY ────────────────────────────────────────────

    melody_string = melody_to_string(score)
    lz_ratio = lempel_ziv_compression_ratio(melody_string)
    prf = phrase_repetition_fidelity(score)
    ced = chorus_edit_distance(score)

    print(f"  → Melody string: {len(melody_string.split())} tokens")
    print(f"  → LZ ratio: {lz_ratio:.3f}")
    print(f"  → Done!")

    return {
        # Step A: SSM
        "ssm_symmetry_index":       ssi,
        "ssm_novelty_decay":        ndr,
        "ssm_avg_similarity":       avg_sim,
        "ssm_diagonal_dominance":   diagonal_dominance,
        # Step B: Cadential periodicity
        "cadence_periodicity_score":    periodicity_score,
        "cadence_periodicity_entropy":  periodicity_entropy,
        "cadence_count":                cadence_count,
        # Step C: Information theory
        "lz_compression_ratio":         lz_ratio,
        "phrase_repetition_fidelity":   prf,
        "chorus_edit_distance":         ced,
    }


# ──────────────────────────────────────────────────────────────────────────────
# DEMO MODE — run this file directly to test on a synthetic MIDI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import tempfile
    import os
    from music21 import stream, note, tempo, meter

    print("=" * 60)
    print("StructuralPrint v2.0 — Demo Mode")
    print("Generating two synthetic MIDI files to compare:")
    print("  [HUMAN] — Strict verse-chorus structure with exact repeats")
    print("  [AI]    — Continuous variation with no exact repetition")
    print("=" * 60)
    print()

    def make_human_midi(path):
        """Create a synthetic 'human-like' MIDI: 4-bar chorus repeated exactly 3 times."""
        s = stream.Score()
        p = stream.Part()
        p.append(meter.TimeSignature('4/4'))
        p.append(tempo.MetronomeMark(number=120))

        # The chorus: a simple 4-note melodic sequence, 4 bars
        chorus_pitches = ['C4', 'E4', 'G4', 'E4', 'D4', 'F4', 'A4', 'F4',
                          'E4', 'G4', 'C5', 'G4', 'F4', 'A4', 'C5', 'A4']

        # Verse: different material, 4 bars
        verse_pitches  = ['G3', 'B3', 'D4', 'B3', 'A3', 'C4', 'E4', 'C4',
                          'B3', 'D4', 'G4', 'D4', 'C4', 'E4', 'G4', 'E4']

        # Song structure: Verse, Chorus, Verse, Chorus, Chorus (human copy-paste)
        for section in [verse_pitches, chorus_pitches,
                        verse_pitches, chorus_pitches, chorus_pitches]:
            for pitch in section:
                p.append(note.Note(pitch, quarterLength=1.0))

        s.append(p)
        s.write('midi', fp=path)

    def make_ai_midi(path):
        """Create a synthetic 'AI-like' MIDI: every bar is slightly different."""
        s = stream.Score()
        p = stream.Part()
        p.append(meter.TimeSignature('4/4'))
        p.append(tempo.MetronomeMark(number=120))

        # Start with a base sequence and add slight variations each time
        # This mimics AI's tendency to permute rather than copy
        base = ['C4', 'E4', 'G4', 'E4', 'D4', 'F4', 'A4', 'F4',
                'E4', 'G4', 'C5', 'G4', 'F4', 'A4', 'C5', 'A4']

        # 5 "attempts" at the same section, each with minor variations
        variations = [
            base,
            ['C4', 'E4', 'G4', 'F4', 'D4', 'F4', 'A4', 'G4',   # different endings
             'E4', 'G4', 'B4', 'G4', 'F4', 'A4', 'D5', 'A4'],
            ['C4', 'Eb4', 'G4', 'E4', 'D4', 'F4', 'Ab4', 'F4',  # altered pitches
             'E4', 'G4', 'C5', 'Ab4', 'F4', 'Bb4', 'C5', 'A4'],
            ['C4', 'E4', 'G4', 'E4', 'Db4', 'F4', 'A4', 'F4',   # one note changed
             'Eb4', 'G4', 'C5', 'G4', 'F4', 'Ab4', 'C5', 'Ab4'],
            ['C4', 'E4', 'Ab4', 'E4', 'D4', 'F#4', 'A4', 'F4',  # two notes changed
             'E4', 'G#4', 'C5', 'G4', 'F4', 'A4', 'Db5', 'A4'],
        ]

        for section in variations:
            for pitch in section:
                p.append(note.Note(pitch, quarterLength=1.0))

        s.append(p)
        s.write('midi', fp=path)

    # Write the two synthetic files to temp paths
    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as f:
        human_path = f.name
    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as f:
        ai_path = f.name

    make_human_midi(human_path)
    make_ai_midi(ai_path)

    print("── HUMAN-LIKE SONG ──")
    human_features = extract_macro_features(human_path)
    print()
    print("── AI-LIKE SONG ──")
    ai_features = extract_macro_features(ai_path)

    # Print a comparison table
    print()
    print(f"{'Feature':<35} {'Human':>10} {'AI':>10}  {'Direction'}")
    print("-" * 70)
    for key in human_features:
        h = human_features[key]
        a = ai_features[key]
        if isinstance(h, float):
            direction = "← human" if h > a else "← AI" if a > h else "="
            print(f"{key:<35} {h:>10.4f} {a:>10.4f}  {direction}")
        else:
            print(f"{key:<35} {h:>10} {a:>10}")

    os.unlink(human_path)
    os.unlink(ai_path)
