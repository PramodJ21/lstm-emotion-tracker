from pathlib import Path

import torch
from torch import nn

from reader import MOODS, tokens

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "model.pt"
MOOD_CHECKPOINT = ROOT / "model.mood.pt"


class StoryLSTM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 64)
        self.dropout = nn.Dropout(0.2)
        self.lstm = nn.LSTM(64, 64, batch_first=True)
        self.classifier = nn.Linear(64, len(MOODS))

    def forward(self, ids, state=None):
        embedded = self.dropout(self.embedding(ids))
        output, state = self.lstm(embedded, state)
        return self.classifier(self.dropout(output)), state


def encode(words, vocabulary):
    return [vocabulary.get(word, 0) for word in words]


def load_model(path=CHECKPOINT):
    torch.set_num_threads(1)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    vocabulary = checkpoint["vocabulary"]
    model = StoryLSTM(len(vocabulary) + 1)
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), vocabulary


def predictor(model, vocabulary):
    @torch.inference_mode()
    def predict(text, state):
        ids = torch.tensor([encode(tokens(text), vocabulary)], dtype=torch.long)
        logits, state = model(ids, state)
        return logits[0, -1].softmax(dim=0).tolist(), state

    return predict
