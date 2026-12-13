import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from corpus import CORPUS, UNLABELED, read_story, split_paths, vocabulary_for
from model import CHECKPOINT, MOOD_CHECKPOINT, StoryLSTM, encode, load_model
from reader import MOODS, WORDS_PER_GROUP, Mood

CHUNK_SIZE = 128
WORD_DROPOUT = 0.15


def metrics(labels, predictions):
    confusion = [[0] * len(MOODS) for _ in MOODS]
    for target, prediction in zip(labels, predictions, strict=True):
        confusion[target][prediction] += 1
    recall, f1, support = {}, [], {}
    for index, mood in enumerate(MOODS):
        actual = sum(confusion[index])
        predicted = sum(row[index] for row in confusion)
        correct = confusion[index][index]
        support[mood] = actual
        recall[mood] = correct / actual if actual else 0.0
        f1.append(2 * correct / (actual + predicted) if actual + predicted else 0.0)
    return {"macro_f1": sum(f1) / len(MOODS), "recall": recall, "support": support}


@torch.inference_mode()
def evaluate(model, stories):
    model.eval()
    labels, predictions = [], []
    for ids, targets in stories:
        logits, _ = model(ids)
        mask = targets != UNLABELED
        labels.extend(targets[mask].tolist())
        predictions.extend(logits[0, mask].argmax(dim=-1).tolist())
    return metrics(labels, predictions), metrics(labels, [0] * len(labels))


@torch.inference_mode()
def evaluate_group_moods(model, stories):
    model.eval()
    labels, raw, displayed = [], [], []
    for ids, targets in stories:
        logits, _ = model(ids)
        ends = list(range(WORDS_PER_GROUP - 1, len(targets), WORDS_PER_GROUP))
        if len(targets) % WORDS_PER_GROUP:
            ends.append(len(targets) - 1)
        probabilities = logits[0, ends].softmax(dim=-1).tolist()
        mood = Mood()
        for label, scores in zip(targets[ends].tolist(), probabilities, strict=True):
            mood.update(scores)
            if label != UNLABELED:
                labels.append(label)
                raw.append(max(range(len(MOODS)), key=scores.__getitem__))
                displayed.append(mood.index)
    return {"raw": metrics(labels, raw), "smoothed": metrics(labels, displayed)}


def apply_label_file(path, stories, story_ids):
    records = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            story = record["story"]
            if story in records:
                raise ValueError(f"Duplicate story in label file: {story}")
            records[story] = record

    labeled = {}
    for split, ids in story_ids.items():
        labeled[split] = []
        for story, (words, _) in zip(ids, stories[split], strict=True):
            record = records.get(story)
            if record is None or record["split"] != split or record["word_count"] != len(words):
                raise ValueError(f"Label file does not match the corpus and split for {story}")

            targets = [UNLABELED] * len(words)
            previous_end = 0
            for boundary in record["boundaries"]:
                end = boundary["word_end"]
                if not previous_end < end <= len(words) or (end % WORDS_PER_GROUP and end != len(words)):
                    raise ValueError(f"Invalid playback boundary {end} for {story}")
                previous_end = end
                mood = boundary["mood"]
                if mood is not None:
                    targets[end - 1] = MOODS.index(mood)
            labeled[split].append((words, targets))
    return labeled


def encode_stories(stories, vocabulary):
    return [(torch.tensor([encode(words, vocabulary)]), torch.tensor(targets))
            for words, targets in stories if words]


def train_epoch(model, stories, weights, optimizer, rng):
    model.train()
    order = list(range(len(stories)))
    rng.shuffle(order)
    for index in order:
        ids, targets = stories[index]
        state = None
        for start in range(0, targets.numel(), CHUNK_SIZE):
            chunk = ids[:, start:start + CHUNK_SIZE]
            chunk = chunk.masked_fill(torch.rand(chunk.shape) < WORD_DROPOUT, 0)
            gold = targets[start:start + CHUNK_SIZE]
            mask = gold != UNLABELED
            if not mask.any():
                with torch.no_grad():
                    _, state = model(chunk, state)
            else:
                optimizer.zero_grad()
                logits, state = model(chunk, state)
                loss = F.cross_entropy(logits[0, mask], gold[mask], weight=weights, reduction="sum")
                (loss / mask.sum()).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            state = tuple(value.detach() for value in state)


def main():
    parser = argparse.ArgumentParser(description="Train the fairy-tale LSTM and evaluate held-out stories.")
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--labels", choices=("primary", "mood"), default="primary",
                        help="Train on sentence-end primary emotion or playback-boundary mood.")
    parser.add_argument("--label-file", type=Path, metavar="JSONL",
                        help="Load playback-boundary mood targets from a label_moods.py export.")
    parser.add_argument("--compare", type=Path, metavar="CHECKPOINT",
                        help="Score an existing checkpoint on the same held-out mood targets.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--exclude", action="append", default=[], metavar="COLLECTION/STORY",
                        help="Exclude a demo or retelling by its Alm collection and filename stem.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.label_file and (args.labels != "mood" or args.output is None):
        parser.error("--label-file requires --labels mood and an explicit --output")
    if args.compare and args.labels != "mood":
        parser.error("--compare requires --labels mood")
    output = args.output or (MOOD_CHECKPOINT if args.labels == "mood" else CHECKPOINT)
    if args.compare and args.compare.resolve() == output.resolve():
        parser.error("--compare and --output must refer to separate checkpoints")

    torch.set_num_threads(1)
    rng = Random(args.seed)
    paths = split_paths(args.corpus, args.seed, args.exclude)
    story_ids = {name: [f"{p.parent.parent.name}/{p.stem}" for p in split] for name, split in paths.items()}
    if args.compare:
        reference_metrics = args.compare.with_suffix(".metrics.json")
        if not args.compare.is_file() or not reference_metrics.is_file():
            parser.error("--compare requires both the checkpoint and its .metrics.json report")
        reference_report = json.loads(reference_metrics.read_text(encoding="utf-8"))
        if reference_report["stories"] != story_ids:
            parser.error("The comparison checkpoint must use the same story split.")
        reference_model, reference_vocabulary = load_model(args.compare)
    stories = {name: [read_story(path, label_source=args.labels) for path in split]
               for name, split in paths.items()}
    if args.label_file:
        stories = apply_label_file(args.label_file, stories, story_ids)
    vocabulary = vocabulary_for(stories["train"])
    datasets = {name: encode_stories(split, vocabulary) for name, split in stories.items()}
    counts = Counter(target for _, targets in stories["train"] for target in targets if target >= 0)
    if min(counts[label] for label in range(len(MOODS))) == 0:
        raise ValueError("The training split must contain all six classes.")
    weights = torch.tensor([1 / counts[label] for label in range(len(MOODS))])
    weights /= sum(weights[label] * counts[label] for label in range(len(MOODS))) / sum(counts.values())

    torch.manual_seed(args.seed)
    model = StoryLSTM(len(vocabulary) + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    best_score, best_epoch = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        train_epoch(model, datasets["train"], weights, optimizer, rng)
        validation, _ = evaluate(model, datasets["validation"])
        score = validation["macro_f1"]
        print(f"Epoch {epoch:2d} | validation macro F1 {score:.3f}", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_weights = {name: value.detach().clone() for name, value in model.state_dict().items()}

    model.load_state_dict(best_weights)
    test, baseline = evaluate(model, datasets["test"])
    report = {
        "seed": args.seed,
        "label_source": args.labels,
        "selected_epoch": best_epoch,
        "training": {
            "epochs": args.epochs,
            "class_weighting": "inverse frequency",
            "word_dropout": WORD_DROPOUT,
        },
        "validation_macro_f1": best_score,
        "excluded": args.exclude,
        "stories": story_ids,
        "test": test,
        "always_neutral": baseline,
    }
    if args.label_file:
        report["label_file"] = str(args.label_file)
        report["labeled_boundaries"] = {
            split: sum(label != UNLABELED for _, targets in data for label in targets)
            for split, data in stories.items()
        }
    if args.labels == "mood":
        report["group_mood_test"] = evaluate_group_moods(model, datasets["test"])
    if args.compare:
        reference_test = encode_stories(stories["test"], reference_vocabulary)
        report["reference"] = {
            "checkpoint": str(args.compare),
            "group_mood_test": evaluate_group_moods(reference_model, reference_test),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": best_weights, "vocabulary": vocabulary}, output)
    output.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("test", "always_neutral", "group_mood_test", "reference")
                      if key in report}, indent=2))


if __name__ == "__main__":
    main()
