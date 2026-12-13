import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from corpus import UNLABELED
from model import CHECKPOINT, StoryLSTM, encode, load_model, predictor
from reader import MOODS, reading_groups, tokens
from train import apply_label_file


class ModelTests(unittest.TestCase):
    def test_streaming_matches_full_forward_at_group_boundaries(self):
        text = "‘Look there,’ cried Mira.\n\nThe fox crossed the road!"
        if CHECKPOINT.exists():
            model, vocabulary = load_model()
        else:
            torch.set_num_threads(1)
            torch.manual_seed(21)
            vocabulary = {word: index for index, word in enumerate(dict.fromkeys(tokens(text)), 1)}
            model = StoryLSTM(len(vocabulary) + 1).eval()
        predict = predictor(model, vocabulary)
        with torch.inference_mode():
            full_ids = torch.tensor([encode(tokens(text), vocabulary)])
            all_scores = model(full_ids)[0][0].softmax(dim=-1)

        cursor, state = 0, None
        for group in reading_groups(text)[0]:
            cursor += len(tokens(group["text"]))
            scores, state = predict(group["text"], state)
            torch.testing.assert_close(torch.tensor(scores), all_scores[cursor - 1],
                                       rtol=1e-5, atol=1e-6)
        self.assertEqual(cursor, len(all_scores))

    def test_label_file_applies_reconciled_targets_and_masks_disagreement(self):
        story = "Grimms/example"
        words = tokens("The door slammed. They ran.")
        data = {"train": [(words, [0] * len(words))]}
        ids = {"train": [story]}
        record = {
            "story": story,
            "split": "train",
            "word_count": len(words),
            "boundaries": [
                {"word_end": 3, "mood": "surprise"},
                {"word_end": 5, "mood": None},
            ],
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "labels.jsonl"
            path.write_text(json.dumps(record), encoding="utf-8")
            expected = [UNLABELED, UNLABELED, MOODS.index("surprise"), UNLABELED, UNLABELED]
            self.assertEqual(apply_label_file(path, data, ids), {"train": [(words, expected)]})

            record["boundaries"][0]["word_end"] = 2
            path.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid playback boundary"):
                apply_label_file(path, data, ids)
