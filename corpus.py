from collections import Counter
from pathlib import Path
from random import Random

from reader import MOODS, WORDS_PER_GROUP, tokens

CORPUS = Path(__file__).resolve().parent / "alm-fairy-tales"
COLLECTIONS = ("Grimms", "HCAndersen", "Potter")
LABELS = {
    "N": "neutral",
    "H": "joy",
    "Sa": "sadness",
    "F": "fear",
    "Su+": "surprise",
    "Su-": "surprise",
    "A": "anger-disgust",
    "D": "anger-disgust",
}
MOOD_LABELS = {
    "N": "neutral",
    "H": "joy",
    "S": "sadness",
    "F": "fear",
    "+": "surprise",
    "-": "surprise",
    "A": "anger-disgust",
    "D": "anger-disgust",
}
UNLABELED = -100


def alm_sentences(path):
    # The original annotations mix ASCII and legacy Western European text.
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("iso-8859-1")

    for index, line in enumerate(text.split("\n")):
        if not line.strip():
            continue
        sentence_id, primary, mood, sentence = line.split("\t", 3)
        if sentence_id != f"{index}:{index}":
            raise ValueError(f"Unexpected sentence ID at {path}:{index + 1}")
        yield index, primary, mood, tokens(sentence)


def read_story(path, *, label_source="primary"):
    labels = MOOD_LABELS if label_source == "mood" else LABELS
    words, sentence_ends = [], []
    for _, primary, mood, sentence_words in alm_sentences(path):
        annotations = mood if label_source == "mood" else primary
        first, second = annotations.split(":")
        if sentence_words:
            words.extend(sentence_words)
            label = MOODS.index(labels[first]) if first == second else UNLABELED
            sentence_ends.append((len(words) - 1, label))

    targets = [UNLABELED] * len(words)
    for end, label in sentence_ends:
        if label_source == "mood":
            # The last completed sentence at each boundary supplies its target,
            # including when that sentence has a masked label.
            end = aligned_group_end(end + 1, len(words)) - 1
        targets[end] = label
    return words, targets


def aligned_group_end(sentence_end, word_count):
    """Return the one-based word offset of the first available playback boundary."""
    next_boundary = ((sentence_end - 1) // WORDS_PER_GROUP + 1) * WORDS_PER_GROUP
    return min(next_boundary, word_count)


def split_paths(root, seed, excluded=()):
    rng = Random(seed)
    all_splits = {"train": [], "validation": [], "test": []}
    excluded = set(excluded)
    for name in COLLECTIONS:
        paths = sorted((root / name / "emmood").glob("*.emmood"))
        if not paths:
            raise ValueError(f"No Alm annotations found for {name} in {root}")
        paths = [path for path in paths if f"{name}/{path.stem}" not in excluded]
        rng.shuffle(paths)
        held_out = round(len(paths) * 0.15)
        all_splits["test"].extend(paths[:held_out])
        all_splits["validation"].extend(paths[held_out:2 * held_out])
        all_splits["train"].extend(paths[2 * held_out:])
    return all_splits


def vocabulary_for(stories):
    counts = Counter(word for words, _ in stories for word in words)
    return {
        word: index
        for index, word in enumerate(sorted(word for word, count in counts.items() if count >= 2), 1)
    }
