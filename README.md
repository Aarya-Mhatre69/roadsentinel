<div align="center">

<img src="src/roadsentinel/web/logo.svg" width="72" alt="RoadSentinel logo">

# RoadSentinel

**Indian number plate recognition (ANPR / ALPR) from traffic video. One record per vehicle. Multi-frame plate voting.**

Vehicle detection · vehicle tracking · plate detection · plate OCR · voting · unique vehicle count · CSV export · runs offline on CPU

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab.svg)
![ONNX Runtime](https://img.shields.io/badge/ONNX-Runtime-005ced.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-local%20app-009688.svg)
![Tests](https://img.shields.io/badge/tests-192%20passing-2ea44f.svg)
![Status](https://img.shields.io/badge/status-early%20build-orange.svg)

<img src="assets/roadsentinel-demo.gif" width="860" alt="RoadSentinel demo: vehicles tracked, plate frames voting, one record per vehicle">

<sub>▶ <a href="assets/roadsentinel-demo.mp4">Watch with sound (MP4, 21 s)</a> · made with <a href="https://github.com/latent-spaces/brag">/brag</a> · all plates shown are made up</sub>

</div>

---

## What it does

Upload a road video. Get back:

- **Every vehicle, once.** Tracked across frames, so you get a unique count rather than a detection per frame.
- **Its number plate.** It reads 18 pictures of each vehicle, and they vote character by character.
- **Confirmed or unsure.** Weak or conflicting readings are flagged with the reasons, never guessed.
- **Vehicle details:** type, best snapshot, time in view, movement, size, plate crops, and the score for each character.
- **CSV export**, and a local web workspace to browse the results.

No cloud. No API key. No sign-up. Video stays on your machine.

## Pipeline

```
video ─► vehicle detector ─► tracker ─► best 18 views per vehicle
     ─► plate detector ─► 2-piece crop split ─► 2 OCR readers averaged
     ─► quality-weighted vote ─► Indian plate-layout + state-code check
     ─► confirmed / unsure ─► merge tracks by plate ─► one record per vehicle
```

| Stage | Model / method |
|---|---|
| Vehicle detection | IISc UVH-26 RT-DETRv2-S (trained on Indian traffic), fallback D-FINE-S |
| Tracking | ByteTrack-style tracker |
| Plate detection | YOLOv9-t 640 (open-image-models, ONNX) |
| Plate OCR | fast-plate-ocr `cct_s_v1` + `cct_xs_v2`, averaged per picture |
| Two-row plates | Split between the rows, each row read separately |
| One-row plates | Split at the middle gap, which roughly doubles the pixels per character |
| Voting | Log-probability vote weighted by quality; needs ≥3 independent frames plus confidence, margin and per-position thresholds |
| Layout rule | `LL D{1,2} L{0,3} DDDD` and the BH series; a real state code is required; a reading the rule changed is never auto-confirmed |

## Quick start

```bash
git clone https://github.com/Aarya-Mhatre69/roadsentinel
cd roadsentinel
pip install -e ".[dev]"
python -m roadsentinel.sources fetch open-image-models   # plate detector
python -m roadsentinel.sources fetch fast-plate-ocr      # plate readers
python run.py                                            # http://127.0.0.1:8765
```

Model files are pinned by SHA-256 in [`sources.json`](src/roadsentinel/sources.json) and are not shipped in this repo.
For a vehicle model, see [Models](#models).

## Status

Early build. This is an honest scoreboard, not marketing.

| Measured on | Result |
|---|---|
| 16-vehicle private development set | 11/16 plates exact · 7/157 wrong characters · 3 confirmed · **0 wrong confirmations** |
| 3 Delhi 4K clips, 178 vehicle records | 8 confirmed. 7 of them match the crops by eye; 1 is not yet verified |
| Human-labelled test set | Tool and `/label` page ready ([how](docs/plate-testset.md)); labels in progress. No accuracy is claimed yet |

Most vehicles in far-away footage get no confirmed plate because the plate is only a few pixels tall.
The system says "unsure" instead of guessing. Details: [docs/plate-reading.md](docs/plate-reading.md).

## Models

| Use | File | Notes |
|---|---|---|
| Vehicles (preferred) | `models/uvh26_rtdetrv2_s/UVH-26-MV-RT-DETRv2-S.pth` | IISc, India-trained; experimental adapter, needs PyTorch and Transformers |
| Vehicles (fallback) | `models/dfine_s_coco/model.onnx` | General COCO model; people are dropped |
| Plate detector | `models/plates/yolo-v9-t-640-license-plates-end2end.onnx` | Check the licence before commercial use (YOLOv9-based) |
| Plate readers | `models/plates/cct_s_v1_global.onnx`, `cct_xs_v2_global.onnx` | India is not in their training regions; fine-tuning is planned |

## Roadmap

- [x] One record per vehicle, multi-frame plate voting, CSV
- [x] Two-reader ensemble, Indian plate-layout rule
- [x] Synthetic Indian plate generator ([docs](docs/synthetic-plates.md))
- [x] Cloud fine-tuning notebook ([docs](docs/training.md))
- [x] Plate test-set tool + labelling page ([docs](docs/plate-testset.md))
- [x] Faster runs: about 40% fewer plate searches by skipping vehicles too small to read (clips now 1–2 min on CPU)
- [ ] Independent human-checked Indian plate test set (labelling)
- [ ] Plate reader fine-tuned on Indian plates
- [ ] GPU and batch speed-up
- [ ] Traffic violation checks (helmet, triple riding, red light): later, with human review

## Docs

[Plate reading](docs/plate-reading.md) · [Test set](docs/plate-testset.md) · [Synthetic plates](docs/synthetic-plates.md) · [Training](docs/training.md) ·
[Plate data search](docs/plate-data.md) · [Vehicle benchmark](docs/bench-vehicles.md) · [Data sources](docs/data-sources.md) · [Roadmap](docs/roadmap.md)

## Develop

```bash
python -m pytest        # 192 tests
```

```
src/roadsentinel/        pipeline, detect, track, plates (voting), plate_models, app, jobs
                         synth + plate_glyphs (synthetic plates), training, reader_eval, bench, sources
src/roadsentinel/web/    landing page + workspace (no build step, no external requests)
cloud/                   plate-reader training notebook
docs/                    method notes and measured results
```

## Privacy and responsible use

Footage shows people and number plates. Use only footage you are allowed to use. Results stay in `data/`
until you delete them. The app has no sign-in and listens on localhost only. **This is not a government
service and issues no fines.** Any enforcement use needs device approval under the local rules (in India,
CMVR Rule 167A) and human review. Every plate in the code and tests is made up.

## License

Code: [Apache-2.0](LICENSE). Model weights belong to their authors and are under their own terms.

Landing-page layout adapted from a design reference by @hamida_jannat. Brand, wording and artwork are our own.

<sub>Keywords: ANPR, ALPR, LPR, automatic number plate recognition, license plate recognition, Indian number plate, India ANPR, vehicle detection, vehicle tracking, vehicle counting, traffic video analytics, plate OCR, multi-frame OCR voting, ONNX, RT-DETR, YOLOv9, fast-plate-ocr, ByteTrack, FastAPI, computer vision, smart city, road safety, open source</sub>
