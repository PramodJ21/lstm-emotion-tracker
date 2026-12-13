# Story & Stitch

Story & Stitch is a local fairy-tale reader. It highlights three words at a time and updates the cloth doll from the same LSTM prediction. The built-in sample, *Mira and the Lost Lantern*, is original and sits outside the Alm corpus.

## Run locally

From this directory, create an environment, install Flask and the CPU build of PyTorch, train the model, and start the reader.

```sh
python -m venv .venv
.venv/bin/python -m pip install 'Flask>=3.1,<4'
.venv/bin/python -m pip install 'torch>=2.10,<3' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python train.py
.venv/bin/python app.py
```

Open [the local reader](http://127.0.0.1:5000). The sample opens paused and neutral. Choose **Change story** to paste text or select a UTF-8 `.txt` file, then **Load story**. **Step** advances one group while paused. **Restart** clears the highlight, resets the mood and recurrent state, and leaves playback paused.

## Training and verification

The trainer uses the existing `alm-fairy-tales` directory. It keeps sentences whose two primary labels agree and maps those labels to the six display classes. Disagreements stay in the word stream and contribute no classification loss. The model carries state across sentences and detaches it every 128 tokens. The seeded split assigns whole stories within each collection. The training split supplies the vocabulary and inverse-frequency class weights. During training, 15% of word tokens are randomly replaced with the unknown token so the LSTM learns to use surrounding context. Validation macro F1 selects the saved epoch. To exclude a different demo or a known retelling, pass `--exclude COLLECTION/STORY` for each corpus filename stem.

Training writes `model.pt` and `model.metrics.json`. The report records story assignments, held-out macro F1 and per-class recall, and the always-neutral baseline. Playback scores after each group, so mid-sentence scores are estimates learned from sentence-end supervision. The displayed mood blends in 35% of each prediction and changes when a competing mood leads by at least 8 percentage points.

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python walkthrough.py
```

The walkthrough prints every expression change with the corresponding word group. Pass a UTF-8 text file as its argument to check another tale.

## College demo comparison

The mood experiment uses Alm's human annotations for the mood of the surrounding story section. It scores an agreed mood at the first playback boundary at or after its sentence ends. When several sentences end at the same boundary, the most recent completed sentence supplies the target. A disagreement masks that target. The words still update the LSTM state.

```sh
.venv/bin/python train.py --labels mood --compare model.pt
.venv/bin/python app.py --checkpoint model.mood.pt
```

The experiment saves `model.mood.pt` and `model.mood.metrics.json`. Compare the two checkpoints using the report's `group_mood_test` results. Both use the same labeled boundaries in the same held-out stories. For the smoothed score, the evaluator applies the same running average and switching threshold as playback across every group. Scores cover the available sentence-mood labels aligned to playback. Measuring transition timing or correctness at unannotated groups would require separate labels.

Run `app.py` without a checkpoint argument to try the original model, or use `walkthrough.py --checkpoint model.mood.pt STORY.txt` to inspect expression changes in the terminal.

On the 27 held-out stories, the original and mood-trained models scored 0.324 and 0.319 raw macro F1, respectively. With playback smoothing, they scored 0.300 and 0.320. Smoothed sadness recall rose from 13.6% to 26.1%, while anger/disgust recall fell from 10.6% to 8.5%.

For a side-by-side example, upload [The Old Church Bell](held-out-demo.txt) in both versions. In groups 109–117, the mood-trained doll holds joy while the parents welcome their child, and the original displays neutral. Both display neutral at group 118. The file is the full Hans Christian Andersen story as included in Alm's corpus, with annotation columns removed and one sentence per line. See [Cecilia Alm's corpus notice and license](alm-fairy-tales/HCAndersen/readme.txt).

## Reconciled human labels

`label_moods.py` exports `mood-labels.jsonl` from the same Alm story split. Each record names the source story and lists the first playable boundary for each completed sentence, keeping the latest sentence if several end in the same group. The export maps each annotator's vote to the six display classes before checking agreement. For example, positive and negative surprise both map to surprise.

`word_end` is the one-based index of the last word in a playback group. A null mood or an omitted boundary should be masked. The original votes are included for auditing. Persistence marks a continued non-neutral mood when both annotators marked the current sentence's primary emotion neutral. Onset, transition, and recovery mark changes relative to the immediately preceding completed sentence when its mood is also agreed. The export retains Alm's human annotations and uses rules to reconcile and align them. See [the corpus notice and license](alm-fairy-tales/Grimms/readme.txt).

```sh
.venv/bin/python label_moods.py
```

To train a separate checkpoint from the reconciled labels and compare it with the previous mood model:

```sh
.venv/bin/python train.py --labels mood --label-file mood-labels.jsonl --output model.reconciled.pt --compare model.mood.pt
.venv/bin/python app.py --checkpoint model.reconciled.pt
```

The resulting `model.reconciled.metrics.json` scores both checkpoints on the same reconciled held-out targets.
