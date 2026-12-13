import argparse
import json
from collections import Counter
from pathlib import Path

from corpus import CORPUS, LABELS, MOOD_LABELS, aligned_group_end, alm_sentences, split_paths

DEFAULT_OUTPUT = Path(__file__).with_name("mood-labels.jsonl")


def consensus(pair, mapping):
    first, second = (mapping[label] for label in pair.split(":"))
    return first if first == second else None


def mood_boundaries(path):
    sentences = list(alm_sentences(path))
    word_count = sum(len(words) for _, _, _, words in sentences)
    boundaries = {}
    previous_mood = None
    sentence_end = 0
    for index, primary_votes, mood_votes, words in sentences:
        if not words:
            continue
        sentence_end += len(words)
        boundary = aligned_group_end(sentence_end, word_count)
        mood = consensus(mood_votes, MOOD_LABELS)
        kind = "mood"
        if mood is None:
            kind = "disagreement"
        elif previous_mood is not None:
            if mood == "neutral" and previous_mood != "neutral":
                kind = "recovery"
            elif mood != "neutral" and previous_mood == "neutral":
                kind = "onset"
            elif mood != previous_mood:
                kind = "transition"
            elif mood != "neutral" and consensus(primary_votes, LABELS) == "neutral":
                kind = "persistence"
        # The latest completed sentence supplies the target, even on disagreement.
        boundaries[boundary] = {
            "word_end": boundary,
            "sentence_id": index,
            "mood": mood,
            "kind": kind,
            "mood_votes": mood_votes,
        }
        previous_mood = mood
    return word_count, list(boundaries.values())


def main():
    parser = argparse.ArgumentParser(description="Export reconciled human mood labels at playback boundaries.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    counts = Counter()
    with args.output.open("w", encoding="utf-8") as output:
        for split, paths in split_paths(CORPUS, 21).items():
            for path in paths:
                word_count, boundaries = mood_boundaries(path)
                record = {
                    "story": f"{path.parent.parent.name}/{path.stem}",
                    "split": split,
                    "word_count": word_count,
                    "boundaries": boundaries,
                }
                output.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                counts[split] += sum(boundary["mood"] is not None for boundary in boundaries)
    print(f"{args.output} | labeled boundaries by split: {dict(counts)}")


if __name__ == "__main__":
    main()
