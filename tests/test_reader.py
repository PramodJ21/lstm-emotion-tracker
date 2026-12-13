import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from corpus import CORPUS, UNLABELED, read_story, split_paths
from reader import MOODS, Mood, Reading, reading_groups, tokens

JOY = [0, 1, 0, 0, 0, 0]
FEAR = [0, 0, 0, 1, 0, 0]


class ReaderTests(unittest.TestCase):
    def test_groups_preserve_text_and_short_endings(self):
        for final in [" Fine!", " Fine, then."]:
            text = "  ‘Red fox runs’!\r\n\r\n  It’s still raining." + final + "  \n"
            groups, trailing = reading_groups(text)
            self.assertEqual("".join(g["before"] + g["text"] for g in groups) + trailing, text)
            self.assertEqual([len(tokens(group["text"])) for group in groups], [3, 3, len(tokens(final))])
        with self.assertRaises(ValueError):
            reading_groups("! \n")

    def test_smoothing_and_expression_threshold(self):
        mood = Mood()
        mood.update(JOY)
        self.assertEqual(mood.scores, [0.65, 0.35, 0, 0, 0, 0])
        self.assertEqual(MOODS[mood.index], "neutral")
        mood.update(JOY)
        self.assertEqual(MOODS[mood.index], "joy")
        mood.update(FEAR)
        self.assertEqual(MOODS[mood.index], "joy")
        mood.update(FEAR)
        self.assertEqual(MOODS[mood.index], "fear")

        mood = Mood([0.5, 0.5, 0, 0, 0, 0])
        mood.update([2 / 5, 3 / 5, 0, 0, 0, 0])
        self.assertEqual(MOODS[mood.index], "neutral")
        mood.update([17 / 35, 18 / 35, 0, 0, 0, 0])
        self.assertEqual(MOODS[mood.index], "neutral")
        mood = Mood([0.46, 0.54, 0, 0, 0, 0])
        mood.update([0.46, 0.54, 0, 0, 0, 0])
        self.assertEqual(MOODS[mood.index], "joy")

    def test_steps_are_atomic_and_restart_rejects_old_steps(self):
        calls = []

        def predict(text, state):
            calls.append((text, state))
            return JOY, (state or 0) + 1

        reading = Reading("One two three.\n\nFour five!", predict)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: reading.step(0, 0), range(4)))
        self.assertTrue(all(result == results[0] for result in results))
        self.assertEqual(calls, [("One two three.", None)])
        self.assertEqual(results[0][0]["mood"], "neutral")
        snapshot, status = reading.step(1, 0)
        self.assertEqual(status, 200)
        self.assertTrue(snapshot["finished"])
        self.assertEqual(snapshot["mood"], "joy")
        self.assertEqual(calls[-1], ("Four five!", 1))
        self.assertEqual(reading.step(2, 0)[1], 409)
        restarted = reading.restart(0)
        self.assertEqual((restarted["index"], restarted["mood"]), (-1, "neutral"))
        self.assertEqual(reading.step(0, 0)[1], 409)
        reading.step(0, 1)
        self.assertEqual(calls[-1], ("One two three.", None))
        self.assertEqual(reading.restart(0)["index"], 0)

    def test_mood_targets_align_only_after_the_sentence_is_available(self):
        sentences = [
            ("N:N", "S:S", "Rain fell."),
            ("N:N", "H:H", "The friends finally came home."),
            ("N:N", "F:N", "Steps echoed."),
            ("H:H", "N:N", "All was still."),
            ("N:N", "F:F", "Run now!"),
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "example.emmood"
            path.write_text("".join(f"{i}:{i}\t{primary}\t{mood}\t{text}\n"
                                    for i, (primary, mood, text) in enumerate(sentences)),
                            encoding="utf-8")
            words, targets = read_story(path, label_source="mood")
        expected = [UNLABELED] * len(words)
        expected[2] = MOODS.index("sadness")
        # The later disputed sentence ends at the same group as the joyful sentence.
        expected[11] = MOODS.index("neutral")
        expected[13] = MOODS.index("fear")
        self.assertEqual(targets, expected)

    def test_corpus_splits_whole_stories_and_retains_disagreements_as_context(self):
        excluded = "Grimms/the_water_of_life"
        split = split_paths(CORPUS, seed=21, excluded=[excluded])
        paths = [path for group in split.values() for path in group]
        self.assertEqual(len(paths), len(set(paths)))
        self.assertNotIn(excluded, {f"{p.parent.parent.name}/{p.stem}" for p in paths})
        words, targets = read_story(CORPUS / "Grimms/emmood/the_water_of_life.emmood")
        self.assertEqual(len(words), len(targets))
        first_end = words.index("sons")
        disputed_end = words.index("live", first_end + 1)
        self.assertEqual(targets[first_end], 0)
        self.assertEqual(words[first_end + 1:disputed_end + 1],
                         tokens("This king once fell very ill—so ill that nobody thought he could live."))
        self.assertTrue(all(target == -100 for target in targets[first_end + 1:disputed_end + 1]))


if __name__ == "__main__":
    unittest.main()
