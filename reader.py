import logging
import re
from dataclasses import dataclass, field
from threading import Lock

logger = logging.getLogger(__name__)

WORDS_PER_GROUP = 3
MOODS = ("neutral", "joy", "sadness", "fear", "surprise", "anger-disgust")
WORD = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)


def tokens(text):
    return [
        word.group().casefold().replace("’", "'")
        for word in WORD.finditer(text)
    ]


def reading_groups(text):
    """Keep original text in group spans, with surrounding whitespace separate."""
    words = list(WORD.finditer(text))
    if not words:
        raise ValueError("Enter a story that contains at least one word.")

    groups = []
    cursor = 0
    for index in range(0, len(words), WORDS_PER_GROUP):
        next_group = index + WORDS_PER_GROUP
        end = words[min(next_group, len(words)) - 1].end()
        next_start = words[next_group].start() if next_group < len(words) else len(text)
        # Keep punctuation immediately after a group's last word with that group.
        while end < next_start and not text[end].isspace():
            end += 1
        segment = text[cursor:end]
        content = segment.lstrip()
        groups.append({"before": segment[: len(segment) - len(content)], "text": content})
        cursor = end
    return groups, text[cursor:]


@dataclass
class Mood:
    scores: list[float] = field(default_factory=lambda: [1.0] + [0.0] * (len(MOODS) - 1))
    index: int = 0

    def update(self, prediction):
        self.scores = [
            0.65 * running + 0.35 * current
            for running, current in zip(self.scores, prediction, strict=True)
        ]
        leader = max(range(len(MOODS)), key=self.scores.__getitem__)
        if self.scores[leader] >= self.scores[self.index] + 0.08 - 1e-12:
            self.index = leader


class Reading:
    def __init__(self, text, predict):
        self.groups, self.trailing = reading_groups(text)
        self.predict = predict
        self.lock = Lock()
        self.generation = 0
        self._reset()

    def _reset(self):
        self.index = -1
        self.state = None
        self.mood = Mood()

    def snapshot(self):
        return {
            "index": self.index,
            "generation": self.generation,
            "mood": MOODS[self.mood.index],
            "scores": self.mood.scores,
            "finished": self.index == len(self.groups) - 1,
        }

    def step(self, expected, generation):
        with self.lock:
            if generation != self.generation:
                return self.snapshot(), 409
            if expected == self.index:
                return self.snapshot(), 200
            if expected != self.index + 1 or expected >= len(self.groups):
                return self.snapshot(), 409
            text = self.groups[expected]["text"]
            prediction, state = self.predict(text, self.state)
            self.mood.update(prediction)
            self.index = expected
            self.state = state
            if logger.isEnabledFor(logging.INFO):
                raw_scores = ", ".join(
                    f"{label}={score:.2%}"
                    for label, score in zip(MOODS, prediction, strict=True)
                )
                logger.info("Group %d/%d %r | Raw scores: %s",
                            expected + 1, len(self.groups), text, raw_scores)
            return self.snapshot(), 200

    def restart(self, generation):
        with self.lock:
            if generation == self.generation:
                self.generation += 1
                self._reset()
            return self.snapshot()
