# Story & Stitch

Story & Stitch is a local web app that reads a story three words at a time and changes a cloth doll's expression as the story's mood changes. It explores whether a small LSTM can use earlier events to recognize when an emotion begins, persists through ordinary narration, or gives way to another mood.

The reader supports six expressions: neutral, joy, sadness, fear, surprise, and anger/disgust. Paste a story or upload a UTF-8 `.txt` file to try it with your own text.

## Run the reader

Use Git and Python 3.11 or newer. Clone the repository and run the reader with the included mood checkpoint.

```sh
git clone https://github.com/PramodJ21/lstm-emotion-tracker.git
cd lstm-emotion-tracker
python -m venv .venv
.venv/bin/python -m pip install 'Flask>=3.1,<4'
.venv/bin/python -m pip install 'torch>=2.10,<3' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python app.py --checkpoint model.mood.pt
```

Keep the terminal running and open [the local reader](http://127.0.0.1:5000). The built-in story, *Mira and the Lost Lantern*, starts paused. **Play** advances the highlight automatically, **Step** advances one group, and **Restart** resets playback and the doll's expression. **Change story** opens the text and file inputs. The app terminal prints each group's text and all six raw scores.

| Checkpoint | Training target |
| --- | --- |
| `model.pt` | Agreed primary emotion at sentence ends. This is the default when running `app.py` without arguments. |
| `model.mood.pt` | Agreed section mood aligned to playback boundaries. Use this checkpoint for the demo. |
| `model.reconciled.pt` | The same mood task with annotator votes mapped to the six display classes before checking agreement. |

## How the reader works

The PyTorch model turns each word into a 64-dimensional embedding, reads it with one forward LSTM layer with 64 hidden units, and projects the hidden output to six emotion scores. Softmax converts the scores to probabilities. Words outside the training vocabulary share an unknown-word token.

Flask keeps the model and each reading's hidden and cell states in memory. It sends the next group through the LSTM, scores it after the group's last word, and saves the resulting state. Starting a new story or restarting clears that state. Playback also handles a final group of one or two words.

The doll starts neutral. Each mood's running score combines 65% of its previous value with 35% of the newest probability. The expression switches when another mood leads the current one by at least eight percentage points.

## Dataset and training

We use Cecilia Alm's English fairy-tale corpus because it provides complete, ordered stories and two human annotations per sentence for both the sentence's primary emotion and the surrounding section's mood. The fixed split contains 122 training stories, 27 validation stories, and 27 test stories from the Grimm, Andersen, and Potter collections. The built-in Mira story is a separate demo. See [Alm's corpus notice and license](alm-fairy-tales/Grimms/readme.txt).

The first experiment supervises agreed primary labels at each sentence's final word. The second supervises agreed section moods at the first three-word boundary at or after the end of the sentence. If several sentences end in the same group, the latest completed sentence supplies the target. Disputed labels are masked from the loss, and their text still updates the recurrent state.

Training preserves word order within each story and detaches the recurrent state every 128 tokens for truncated backpropagation. The vocabulary and inverse-frequency class weights come from the training split. Word dropout replaces 15% of training tokens with the unknown token, and validation macro F1 selects the saved epoch.

To reproduce the checkpoints from the bundled corpus:

```sh
.venv/bin/python train.py
.venv/bin/python train.py --labels mood --compare model.pt
.venv/bin/python label_moods.py
.venv/bin/python train.py --labels mood --label-file mood-labels.jsonl --output model.reconciled.pt --compare model.mood.pt
```

The reconciled label export retains the original human votes and tags boundaries associated with onset, persistence, transition, and recovery. In `mood-labels.jsonl`, `word_end` is the one-based index of the final word in the group. A null mood or an omitted boundary is masked. For a custom corpus split, use `--exclude COLLECTION/STORY` to exclude a demo or a known retelling by filename stem.

## Results and demo

Both models in the first comparison were scored against the same section-mood labels on 27 held-out stories. Smoothing during evaluation matches playback. [Mood comparison report](model.mood.metrics.json)

| Checkpoint | Raw macro F1 | Displayed macro F1 |
| --- | ---: | ---: |
| Primary emotion | 0.324 | 0.300 |
| Section mood | 0.319 | 0.320 |

The reconciled run used a separate comparison with both models scored against the expanded set of agreed labels. Displayed anger/disgust recall rose from 7.8% to 15.6%, while displayed macro F1 fell from 0.315 to 0.311. [Reconciled comparison report](model.reconciled.metrics.json)

For a side-by-side demo, upload [The Old Church Bell](held-out-demo.txt) with each of the first two checkpoints. At groups 109–117, the section-mood model holds joy as the parents welcome their child, while the primary-emotion model displays neutral. Both display neutral at group 118. The demo file contains the full Andersen tale from Alm's corpus, with the annotation columns removed and one sentence per line. [Source annotations](alm-fairy-tales/HCAndersen/emmood/old_chur.emmood) · [Corpus notice and license](alm-fairy-tales/HCAndersen/readme.txt)

The labels describe sections at sentence ends. Measuring exactly when a mood becomes evident, or whether the model is correct at every group, would require finer-grained human annotations. The models can miss indirect emotional cues and hold an incorrect mood across several groups.

## Verify playback

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python walkthrough.py --checkpoint model.mood.pt held-out-demo.txt
```

The tests cover playback, label alignment, smoothing, and agreement between streamed and full-story predictions. The walkthrough prints expression changes next to the corresponding word groups.
