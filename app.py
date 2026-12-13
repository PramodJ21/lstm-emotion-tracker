import argparse
import logging
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from uuid import uuid4

from flask import Flask, jsonify, render_template, request

from reader import Reading

DEMO = Path(__file__).with_name("demo.txt")
DEMO_TITLE = "Mira and the Lost Lantern"
MAX_STORY_BYTES = 1_048_576


def create_app(predict=None, *, checkpoint=None):
    if predict is None:
        from model import CHECKPOINT, load_model, predictor

        try:
            predict = predictor(*load_model(checkpoint or CHECKPOINT))
        except FileNotFoundError as error:
            raise RuntimeError("Train the model with python train.py before starting the reader.") from error

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 8 * MAX_STORY_BYTES
    demo = DEMO.read_text(encoding="utf-8")
    readings = OrderedDict()
    registry_lock = Lock()

    def get_reading(reading_id):
        with registry_lock:
            reading = readings.get(reading_id)
            if reading is not None:
                readings.move_to_end(reading_id)
            return reading

    @app.get("/")
    def index():
        return render_template("index.html", demo_title=DEMO_TITLE)

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="The story must be 1 MiB or smaller."), 413

    @app.post("/api/readings")
    def start():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Send a story as JSON."), 400
        story = demo if payload.get("demo") is True else payload.get("text")
        if not isinstance(story, str):
            return jsonify(error="Enter a story to read."), 400
        try:
            if len(story.encode("utf-8")) > MAX_STORY_BYTES:
                return too_large(None)
            reading = Reading(story, predict)
        except ValueError as error:
            return jsonify(error=str(error)), 400

        reading_id = uuid4().hex
        with registry_lock:
            readings[reading_id] = reading
            if len(readings) > 32:
                readings.popitem(last=False)
        return jsonify(id=reading_id, groups=reading.groups, trailing=reading.trailing,
                       **reading.snapshot()), 201

    @app.post("/api/readings/<reading_id>/<action>")
    def change(reading_id, action):
        reading = get_reading(reading_id)
        if reading is None:
            return jsonify(error="This reading has expired. Load the story again."), 404

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or type(payload.get("generation")) is not int:
            return jsonify(error="A reading generation is required."), 400
        generation = payload["generation"]
        if action == "restart":
            return jsonify(reading.restart(generation))
        if action == "step":
            expected = payload.get("expected")
            if type(expected) is not int or expected < 0:
                return jsonify(error="A nonnegative group index is required."), 400
            snapshot, status = reading.step(expected, generation)
            return jsonify(snapshot), status
        return jsonify(error="Unknown reading action."), 404

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the local story reader.")
    parser.add_argument("--checkpoint", type=Path, help="Load an alternate LSTM checkpoint.")
    args = parser.parse_args()
    logging.basicConfig(format="%(message)s")
    logging.getLogger("reader").setLevel(logging.INFO)
    create_app(checkpoint=args.checkpoint).run(host="127.0.0.1", port=5000)
