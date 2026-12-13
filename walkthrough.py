import argparse
from pathlib import Path

from model import CHECKPOINT, load_model, predictor
from reader import Reading

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print expression changes during playback.")
    parser.add_argument("story", nargs="?", type=Path, default=Path(__file__).with_name("demo.txt"))
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    reading = Reading(args.story.read_text(encoding="utf-8-sig"), predictor(*load_model(args.checkpoint)))
    print(f"{args.story.name} · {len(reading.groups)} groups · starts neutral")
    previous = "neutral"
    for index, group in enumerate(reading.groups):
        snapshot, _ = reading.step(index, 0)
        mood = snapshot["mood"]
        if mood != previous:
            print(f"{index + 1:3d}  {previous} → {mood}  {group['text']!r}")
        previous = mood
