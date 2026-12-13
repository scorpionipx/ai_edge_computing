# Edge AI Lab

Educational software platform for Artificial Intelligence and Edge Computing,
running entirely on a Raspberry Pi 5 with a USB camera. It covers seven lab
applications (L1–L7): system setup, sensor/camera acquisition, databases,
preprocessing, annotation and YOLO training, computer vision, and real-time
Edge AI integration.

> Status: multilingual PyQt6 GUI with lab guides for L1–L7, the L4
> preprocessing viewer and per-student accounts that save progress.

## Requirements

- Python 3.11+
- Raspberry Pi OS 64-bit (target) — development also works on Windows/Linux

## Documentation

Lab guides are Markdown files in `src/edge_ai_lab/guides/<language>/<lab id>.md`.
The application shows each guide on its lab's page (with a working table of
contents); a guide missing in the active language falls back to Romanian.
To add a guide for a lab, drop the file there: no code change is needed.
**Export MD…** and **Export PDF…**, next to the lab's tabs, save the guide
shown as a Markdown file or as a printable A4 PDF with page numbers (laid
out by Qt, so it works offline).

Every guide exists in Romanian (`guides/ro/`) and English (`guides/en/`). The
English guides reuse the scripts of the Romanian ones unchanged, so their
identifiers and on-screen messages stay in Romanian (the text explains them)
and the recorded outputs match. Tests check that both editions have the same
"expected results" checklist, which the **Progress** tab shows in the active
language.

| Document | Language | Content |
|----------|----------|---------|
| [L1 – Configurarea Raspberry Pi 5](src/edge_ai_lab/guides/ro/L1.md) | Romanian, [English](src/edge_ai_lab/guides/en/L1.md) | OS install, direct Ethernet link to the tablet, VNC, SSH, Python venv, USB–UART and camera setup, offline use, system image backup, final checklist |
| [L2 – Interfațarea senzorilor și a camerei](src/edge_ai_lab/guides/ro/L2.md) | Romanian, [English](src/edge_ai_lab/guides/en/L2.md) | UART frame format with CRC, acquisition-unit emulator, receiver with error statistics and CSV export, live plot, camera capture and recording |
| [L3 – Baze de date](src/edge_ai_lab/guides/ro/L3.md) | Romanian, [English](src/edge_ai_lab/guides/en/L3.md) | SQLite data model for sessions, channels, samples, labels, images and annotations; constraints and triggers; bulk import with transactions; queries; durability (`synchronous`, WAL) and index benchmarks with `EXPLAIN QUERY PLAN`; export to labelled windows and YOLO; backups |
| [L4 – Preprocesarea semnalelor și a imaginilor](src/edge_ai_lab/guides/ro/L4.md) | Romanian, [English](src/edge_ai_lab/guides/en/L4.md) | Data emulator, signal validation/filtering/features, image preprocessing and augmentation with box adaptation, YOLO dataset export, viewer |
| [L5 – Adnotarea imaginilor și antrenarea modelelor YOLO](src/edge_ai_lab/guides/ro/L5.md) | Romanian, [English](src/edge_ai_lab/guides/en/L5.md) | Annotation tool, dataset checks, YOLO26n fine-tuning on the Raspberry Pi 5 CPU, IoU/precision/recall/mAP computed step by step, detection on images and camera with timi
| [L6 – Computer Vision](src/edge_ai_lab/guides/ro/L6.md) | Romanian, [English](src/edge_ai_lab/guides/en/L6.md) | ONNX, INT8 and NCNN export, a from-scratch ONNX Runtime detector (preprocessing, decoding, NMS), per-stage benchmarks, video emulator with per-frame ground truth, detection on video and camera |ng |
| [L7 – Integrare Edge AI](src/edge_ai_lab/guides/ro/L7.md) | Romanian, [English](src/edge_ai_lab/guides/en/L7.md) | Threaded real-time pipeline (capture, inference, GUI), FPS/latency/dropped-frame metrics, CPU/RAM/temperature/throttling monitor, events and alerts, CSV logs with offline analysis, autostart with systemd |

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt   # includes Ultralytics + ONNX Runtime (L5, L6)
pip install -e .                      # the app itself (`edge-ai-lab` command)
python -m edge_ai_lab.yolo_models download   # pretrained YOLO models, once
python -m edge_ai_lab.desktop_entry install  # Linux: menu entry, once
```

The last command adds **Edge AI Lab** to the applications menu of Raspberry
Pi OS, started with the virtual environment it is run from. It also lets
the desktop portal recognise the app (ID `edge-ai-lab`); without it, Qt
prints a harmless "Could not register app ID" warning when the app closes.
`python -m edge_ai_lab.desktop_entry remove` deletes it.

`requirements.txt` pins every library, Ultralytics and its PyTorch
dependency included (about 1 GB on the Raspberry Pi). Without the
requirements files, `pip install -e ".[train]"` installs the same training
libraries, unpinned.

The stands work without internet, so the pretrained models are downloaded
in advance into a folder shared by all accounts
(`~/.local/share/ETTI/EdgeAILab/modele_yolo/`, or `$EDGE_AI_LAB_MODELS`):
YOLO26n, YOLO11n, YOLO26s and YOLO26m, about 76 MB in total. `python -m
edge_ai_lab.yolo_models list` shows which are present. The lightest model,
YOLO26n, is always the one suggested.

## Running

```bash
edge-ai-lab
# or
python -m edge_ai_lab
```

## Development

```bash
pytest                 # all tests, including code quality gates
pytest -m quality      # only the code quality gates
pytest -m "not quality"  # only functional tests
ruff format .          # auto-format before committing
ruff check --fix .     # auto-fix lint findings
```

The test suite enforces code quality (`tests/test_code_quality.py`):

| Check | Tool / rule |
|-------|-------------|
| Style, naming, imports (PEP 8), docstrings (PEP 257) | `ruff check` |
| Consistent formatting | `ruff format --check` |
| Type hints (PEP 484) | `mypy --strict` on `src/` |
| Pinned dependencies | every `requirements*.txt` entry is `pkg==x.y.z` |
| Single version number | `pyproject.toml` matches `edge_ai_lab.__version__` |
| Complete translations | every key used in code exists in each catalog, no unused keys |

Tests run headless (Qt `offscreen` platform), so they also work over SSH
and in CI.

## Project layout

```
src/edge_ai_lab/
├── app.py              # entry point (QApplication + main window)
├── settings.py         # persistent preferences (QSettings): language, theme
├── environment.py      # Python / libraries / OS info (used by "Venv")
├── labs.py             # registry of labs L1–L7
├── students.py         # student accounts: folder, SQLite progress, password hash
├── guides/             # lab guides (Markdown): guides/ro/L1.md, guides/en/L1.md
├── preprocessing/      # L4 library: demo_data, signals, images (no GUI)
├── gui/
│   ├── main_window.py  # sign-in screen, then sidebar + page router
│   ├── login_page.py   # sign in or create a student account
│   ├── account_panel.py # Settings → Account: folders, password, sign out
│   ├── progress_panel.py # per-lab Progress tab: status, checklist, notes
│   ├── pages.py        # home and lab pages (guide, tool and Progress tabs)
│   ├── lab_tools.py    # registry of lab tools, built on first use
│   ├── l4_viewer.py    # L4 viewer: demo data, signals, images
│   ├── plot_canvas.py  # Matplotlib figure following the theme
│   ├── background.py   # worker thread for slow tasks
│   ├── settings_page.py # language, theme, Venv and About tabs
│   ├── markdown_view.py # guide viewer: TOC links, shaded code blocks
│   ├── sidebar.py      # button-style navigation, Settings pinned to bottom
│   ├── theme.py        # light / dark palettes (Fusion style)
│   └── venv_panel.py   # Python environment view
└── i18n/
    ├── translator.py   # runtime translator with live language switching
    └── locales/        # ro.json, en.json
tests/                  # pytest suite
```

## Features

The GUI is a single-page application: one window, no menus or popups. The
sidebar's buttons switch the page shown on the right (Home and L1–L7 at the
top, Settings pinned to the bottom); code can switch pages with
`MainWindow.navigate("<page id>")`.

**Settings** groups every preference in tabs:

- **General**: interface language and colour theme (light or dark). Themes
  use Qt's Fusion style with fixed palettes, so the GUI looks the same on
  Raspberry Pi OS, over VNC and on Windows, whatever the desktop theme.
  Both choices apply immediately and are remembered.
- **Venv**: Python version and executable, active virtual environment, OS,
  and all installed libraries in `pip freeze` format. **Copy** puts the full
  report on the clipboard, which is handy when reporting a problem.
- **About**: platform version.
- **Account**: the signed-in student, their folders, password change and
  sign out.

**Lab pages** show the lab's guide. Labs with interactive tools add tabs
next to the guide; a tool is built the first time its tab is opened, so its
libraries do not slow down start-up. Tools are registered in
`gui/lab_tools.py`. The last tab, **Progress**, holds the student's status
for the lab, the guide's "expected results" table as a checklist (checking
an item marks the lab in progress, checking all of them marks it done, shown
with ✓ in the sidebar) and notes saved automatically. It also copies the
`export LUCRU=...` command that the guides use for the work folder.

**Student accounts** (`students.py`). The app starts on a sign-in screen;
each student creates their own account with a username and password they
choose, and signs in again later to resume where they left off (the last
page is restored). Each account is a folder under
`~/.local/share/ETTI/EdgeAILab/studenti/<username>/` (the platform's
app-data folder on other systems) with:

- `progres.sqlite`: lab status, checked results, notes, preferences, and the
  password as a salted scrypt hash (the password itself is never stored);
- `workspace/`: one folder per lab (`workspace/L3`, ...), used by the guides
  as `$LUCRU/Lx` and by the lab tools (e.g. the L4 viewer's demo data).

The password keeps students on a shared stand apart; it does not protect
the files from someone with access to the operating-system account.

**Guest mode** (*Continue as guest* on the sign-in screen) opens a shared
account without a password, in `studenti/_oaspete/` (no username can start
with `_`, so nobody can create or sign in to it as a student). The sign-in
screen, a confirmation dialog, the status bar and **Settings → Account** all
warn that this folder is not password protected and show where it is; its
progress is kept for the next guest.

**L4 → Viewer** (`gui/l4_viewer.py`, logic in `preprocessing/`):

- **Generate demo data** writes reproducible labelled signals and
  YOLO-annotated images (identical to the guide's `emulator_date.py`), so
  the lab works without sensors or a camera;
- **Signals**: raw and preprocessed signal, spectra before/after and a
  scatter of window features, updated as parameters change (Hampel spike
  removal, band-stop, high/low-pass, median, normalisation, windowing);
  features export to CSV;
- **Images**: original and preprocessed image with their boxes, augmentation
  preview, YOLO dataset export (train/val/test, `data.yaml`) in the
  background;
- **Save / Load configuration** uses the same JSON file as the guide's
  scripts, so parameters chosen visually apply unchanged from the terminal.

**L5 → Annotation & training** (`gui/l5_tools.py`, `gui/annotation_canvas.py`,
logic in `datasets.py`, `yolo_models.py`, `training.py`): students bring
their own images and train a YOLO model on them.

- **Datasets** live in the student's workspace (`L5/seturi/<name>/`): the
  images, a YOLO label file next to each annotated one and `clase.txt`, the
  same layout as the guide's `adnotator.py`. Importing skips duplicates,
  reduces photos larger than 1280 px and takes over existing labels.
- **Annotate**: a LabelImg-style editor. Drag to draw a box, click to
  select, drag to move, drag a corner to resize; keys 1–9 choose the class,
  A/D change the image, E marks an image without objects, Del deletes a box.
  Every change is saved at once. Classes can be added, renamed and (when
  unused) removed.
- **Train**: dataset summary (boxes per class, invalid rows), a reproducible
  train/validation(/test) split of the annotated images with `data.yaml`,
  the pretrained model (sorted from the lightest; the lightest is
  preselected and marked as suggested, heavier ones show how many times
  more parameters they have), a button that downloads missing models, and
  the training parameters. Training runs `training.py` in a separate
  process, so the window stays responsive and **Stop** just ends it; a table
  shows the losses and validation metrics after every epoch. Results go to
  `L5/runs/<dataset>_<model>/weights/best.pt`.
- **Export**: the finished runs (with their best validation mAP50-95) and
  an export to ONNX, optionally also INT8, run by `model_export.py` in a
  separate process into `L6/modele/` with a `.json` recording the
  preprocessing (for the L6 scripts' `--config`).

**L6 → Live detection** (`gui/l6_live.py`, logic in `live_detection.py`):
an exported model on the USB camera (or a video file). Frames are captured
and detected in a worker thread with ONNX Runtime – letterbox, network,
decoding of both YOLO output layouts, NMS – without Ultralytics; the panel
shows FPS, per-stage times and the objects found, and the confidence
threshold can be changed live. The camera is released when the tab is left.

## Languages

The interface ships in Romanian (default) and English and can be switched at
runtime from **Settings → General**; the choice is remembered.

To add a language, copy `src/edge_ai_lab/i18n/locales/en.json` to
`<code>.json`, translate the values and set `"_language_name"`. No code
change is needed. A test checks that every catalog defines the same keys.

Widgets that display text implement `retranslate()` and connect it to
`Translator.language_changed`.

## License

Copyright (C) 2026 ScorpionIPX

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version. See [LICENSE](LICENSE) for the full text.

Third-party components keep their own licenses:

| Component | License |
|-----------|---------|
| PyQt6 | GPL-3.0 |
| Qt 6 (PyQt6-Qt6) | LGPL-3.0 |
| PyQt6-sip | BSD-2-Clause |
| NumPy, SciPy | BSD-3-Clause |
| Matplotlib | Matplotlib License (PSF-based, BSD-compatible) |
| OpenCV (opencv-python) | Apache-2.0 |
| YOLO framework (Ultralytics, optional: L5 training) | AGPL-3.0 |

GPL-3.0 code may be combined with AGPL-3.0 code (GPL-3.0 section 13). With the
YOLO framework installed, the combined work is subject to the AGPL-3.0 terms
as well: anyone who interacts with a modified version over a network must be
able to obtain its source code. The application itself does not import
Ultralytics: L5 training runs it in a separate process.
