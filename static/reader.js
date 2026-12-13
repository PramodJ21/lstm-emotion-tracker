"use strict";

const $ = (id) => document.getElementById(id);
const story = $("story");
const dialog = $("story-dialog");
const input = $("story-input");
const play = $("play");
const pause = $("pause");
const step = $("step");
const restart = $("restart");
const speed = $("speed");
const position = $("position");
const moodLabel = $("mood");
const loadDemo = $("load-demo");
const loadStory = $("load-story");
const moods = {
  neutral: "Neutral",
  joy: "Joy",
  sadness: "Sadness",
  fear: "Fear",
  surprise: "Surprise",
  "anger-disgust": "Anger / disgust",
};

let reading = null;
let spans = [];
let highlighted = null;
let playing = false;
let pending = false;
let loading = false;
let timer;
let draftTitle = "Your story";

function updateControls() {
  const canAdvance = reading && !reading.finished;
  play.disabled = !canAdvance || playing || pending || loading;
  pause.disabled = !playing;
  step.disabled = !canAdvance || playing || pending || loading;
  restart.disabled = !reading || pending || loading;
  $("open-story").disabled = pending || loading;
}

function setError(element, message = "") {
  element.textContent = message;
  element.hidden = !message;
}

async function post(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  // Index conflicts return the current snapshot so a retry can resync the UI.
  if (!response.ok && !(response.status === 409 && "index" in data)) {
    throw new Error(data.error || "The reader could not complete this action.");
  }
  return data;
}

function renderStory(groups, trailing) {
  const fragment = document.createDocumentFragment();
  spans = groups.map(({ before, text }) => {
    const span = document.createElement("span");
    span.textContent = text;
    fragment.append(before, span);
    return span;
  });
  fragment.append(trailing);
  story.replaceChildren(fragment);
  highlighted = null;
}

function showSnapshot(snapshot) {
  Object.assign(reading, snapshot);
  highlighted?.removeAttribute("aria-current");
  highlighted = spans[snapshot.index] ?? null;
  if (highlighted) {
    highlighted.setAttribute("aria-current", "true");
    const bounds = highlighted.getBoundingClientRect();
    const pane = story.getBoundingClientRect();
    if (bounds.bottom > pane.bottom - 20 || bounds.top < pane.top + 12) {
      story.scrollTop += bounds.top - pane.top - story.clientHeight / 3;
    }
  } else {
    story.scrollTop = 0;
  }
  position.textContent = snapshot.finished
    ? `Finished · ${spans.length} groups`
    : `${snapshot.index + 1} / ${spans.length} groups`;
  setFace(snapshot.mood);
}

function stop() {
  playing = false;
  clearTimeout(timer);
  updateControls();
}

function schedule() {
  clearTimeout(timer);
  if (playing && !pending) {
    timer = setTimeout(advance, Number(speed.value));
  }
}

async function advance() {
  if (pending || loading || !reading || reading.finished) return;
  pending = true;
  updateControls();
  setError($("reader-error"));
  try {
    showSnapshot(await post(`/api/readings/${reading.id}/step`, {
      expected: reading.index + 1,
      generation: reading.generation,
    }));
    if (reading.finished) stop();
  } catch (error) {
    stop();
    setError($("reader-error"), error.message);
  } finally {
    pending = false;
    updateControls();
    schedule();
  }
}

async function rewind() {
  stop();
  pending = true;
  updateControls();
  setError($("reader-error"));
  try {
    showSnapshot(await post(`/api/readings/${reading.id}/restart`, {
      generation: reading.generation,
    }));
  } catch (error) {
    setError($("reader-error"), error.message);
  } finally {
    pending = false;
    updateControls();
  }
}

async function load(payload, title) {
  if (loading) return;
  stop();
  loading = true;
  updateControls();
  for (const item of $("story-form").elements) item.disabled = true;
  setError($("dialog-error"));
  setError($("reader-error"));
  try {
    const { groups, trailing, ...snapshot } = await post("/api/readings", payload);
    reading = {};
    renderStory(groups, trailing);
    $("story-title").textContent = title;
    showSnapshot(snapshot);
    if (dialog.open) dialog.close();
  } catch (error) {
    if (!reading) position.textContent = "Story unavailable";
    setError($(dialog.open ? "dialog-error" : "reader-error"), error.message);
  } finally {
    loading = false;
    for (const item of $("story-form").elements) item.disabled = false;
    updateControls();
  }
}

play.addEventListener("click", () => {
  playing = true;
  advance();
});
pause.addEventListener("click", stop);
step.addEventListener("click", advance);
restart.addEventListener("click", rewind);
speed.addEventListener("change", schedule);
$("open-story").addEventListener("click", () => {
  stop();
  dialog.showModal();
});
$("close-story").addEventListener("click", () => dialog.close());
dialog.addEventListener("cancel", (event) => {
  if (loading) event.preventDefault();
});
loadDemo.addEventListener("click", () => load({ demo: true }, loadDemo.dataset.title));
input.addEventListener("input", () => { draftTitle = "Your story"; });
$("story-file").addEventListener("change", async (event) => {
  const field = event.currentTarget;
  const [file] = field.files;
  if (!file) return;
  setError($("dialog-error"));
  for (const item of [$("story-file"), input, loadStory, loadDemo]) item.disabled = true;
  try {
    if (!/\.txt$/i.test(file.name)) throw new Error("Choose a .txt file.");
    if (file.size > 1_048_576) throw new Error("The story must be 1 MiB or smaller.");
    try {
      input.value = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
    } catch {
      throw new Error("This file could not be read as UTF-8 text.");
    }
    draftTitle = file.name.replace(/\.txt$/i, "");
  } catch (error) {
    setError($("dialog-error"), error.message);
  } finally {
    field.value = "";
    for (const item of [$("story-file"), input, loadStory, loadDemo]) item.disabled = false;
    if (dialog.open && $("dialog-error").hidden) input.focus();
  }
});
$("story-form").addEventListener("submit", (event) => {
  event.preventDefault();
  load({ text: input.value }, draftTitle);
});

const canvas = $("features");
const context = canvas.getContext("2d");
context.scale(8, 8);
context.lineCap = "round";
context.lineJoin = "round";

function stitch(path, width = .55, dash = [1.4, .55], color = "#492d24") {
  context.strokeStyle = color;
  context.lineWidth = width;
  context.setLineDash(dash);
  context.stroke(new Path2D(path));
}

function buttonEye(x, y, width, height) {
  context.beginPath();
  context.ellipse(x, y, width, height, 0, 0, Math.PI * 2);
  context.fillStyle = "#3b2821";
  context.fill();
  stitch(`M ${x - .6} ${y - .6} l 1.2 1.2 m -1.2 0 l 1.2 -1.2`, .28, [], "#d1a475");
}

const expressions = {
  neutral: {
    brows: "M 34 34 q 3 -1.5 6 -.2 M 59 33.8 q 3 -1.3 6 .2",
    mouth: "M 45 50 q 4.5 2 9 0",
  },
  joy: {
    brows: "M 34 33 q 3 -2.5 6 0 M 59 33 q 3 -2.5 6 0",
    eyes: "M 34 40 q 3 -4 6 0 M 59 40 q 3 -4 6 0",
    mouth: "M 42.5 48 q 7 12 14 0",
  },
  sadness: {
    brows: "M 33.5 35 q 4 0 7 -2.5 M 58.5 32.5 q 3.5 2.5 7 2.5",
    eyeHeight: 1.65,
    mouth: "M 44 52 q 5.5 -6 11 0",
  },
  fear: {
    brows: "M 33 34 q 3 -3.5 7 -3 M 59 31 q 4 -.5 7 3",
    eyeHeight: 2.6,
    mouth: "M 43.5 52 q 6 -8 12 0 q -6 -2.5 -12 0 z",
  },
  surprise: {
    brows: "M 33 33 q 4 -4 8 0 M 58 33 q 4 -4 8 0",
    eyeHeight: 2.8,
    mouth: "M 49.5 46 a 3.3 4.2 0 1 1 0 8.4 a 3.3 4.2 0 1 1 0 -8.4",
  },
  "anger-disgust": {
    brows: "M 33 32.5 l 8 4 M 58 36.5 l 8 -4",
    eyeHeight: 1.5,
    mouth: "M 43.5 52 q 5 -6 11 -2.5",
  },
};

function setFace(mood) {
  if (canvas.dataset.mood === mood) return;
  const face = expressions[mood];
  canvas.dataset.mood = mood;
  moodLabel.dataset.mood = mood;
  moodLabel.textContent = moods[mood];
  context.clearRect(0, 0, 100, 100);
  for (const x of [34.5, 64.5]) {
    const blush = context.createRadialGradient(x, 45.5, 0, x, 45.5, 5.7);
    blush.addColorStop(0, mood === "joy" ? "#bf5b517d" : "#bf5b514c");
    blush.addColorStop(1, "#bf5b5100");
    context.fillStyle = blush;
    context.fillRect(x - 6, 39.5, 12, 12);
  }
  stitch(face.brows);
  if (face.eyes) {
    stitch(face.eyes, .75, [1.1, .32]);
  } else {
    for (const x of [37, 62]) buttonEye(x, 39.4, 2.05, face.eyeHeight ?? 2.25);
  }
  stitch("M 48.2 44.2 q 1.3 .9 2.6 0", .42, [1, .4], "#a16247");
  stitch(face.mouth, .69, [1.25, .38]);
}

setFace("neutral");
load({ demo: true }, loadDemo.dataset.title);
