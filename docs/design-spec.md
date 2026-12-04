# RoadSentinel design spec

> **Scope change, 2026-11-28.** The project now does one thing first: list each vehicle in a video
> and read its number plate (see the [README](../README.md)). The violation, review and notice parts
> below were removed from the code. This document is kept as the longer-term plan.

Status: **draft for review** · 2026-11-26 · Team: project owner and Claude

## 1. Purpose

RoadSentinel finds possible traffic violations in road video, builds an evidence pack, and puts it in front of a human reviewer. It is open source, with a long-term aim of being useful to Indian traffic authorities.

It does not decide that someone is guilty, and this project does not send real fine notices.

### In scope
Speed estimation, plate reading with multi-frame voting, helmet and rider-count checks on motorcycles, human review, and a demo notice flow.

### Out of scope for now
Moving cameras (dashcams), live multi-camera deployment, face recognition, access to real owner records, payments, and the other offence categories in Rule 167A.

### Principles
1. **"Unsure" is a valid answer.** A module abstains when the evidence is weak.
2. **No single-frame verdicts.** Decisions use the whole track.
3. **Every claim has a test set.** We publish the metric, sample count and conditions with each number.
4. **Raw evidence is never altered.** Redaction and enhancement happen on copies.
5. **Generated pixels are not evidence.** Super-resolution output is never shown as proof or used alone to confirm a plate.

## 2. Legal and evidence requirements

This is an engineering summary, not legal advice. Sources are secondary unless marked otherwise.

| Topic | What we found | Effect on design |
|---|---|---|
| Device approval | Rule 167A: devices used to issue a challan need a State-designated authority's approval certificate, renewed yearly [1] | All output is advisory and says so |
| Offences covered | 12 categories, including speed, pillion safety (s.128), helmet (s.129) and registration plate rules [2] | Our four checks relate to the first three; plate reading identifies the vehicle |
| Challan contents | Photo showing the offence and plate; device measurement; date, time and place; provision violated; s.65B(4) Evidence Act certificate signed by an authorised officer [2] | Evidence pack schema, section 8 |
| Notice timing | Within 15 days of the offence [3] | Case records the deadline |
| Retention | Electronic record kept until the challan is disposed of [3] | No automatic deletion of open cases |
| SOP of 28 Oct 2025 | The Supreme Court order directs States and UTs to implement it [4, primary]. **We have not found or read its text** | Open item; requirements may change |
| Data protection | DPDP substantive duties reportedly start May 2027 [5] | Redaction and access control from the start |

To verify with a legal source before any real-world use:
- The Evidence Act was replaced by the Bharatiya Sakshya Adhiniyam, 2023; we believe s.63 corresponds to old s.65B. From background knowledge, not checked this session.
- We understand s.129 exempts turban-wearing Sikhs from the helmet rule. From background knowledge, not checked this session.
- Whether later amendments changed the 2021 notice or evidence rules. A draft amendment to Rules 167 and 167A was reported but not read.

The software **never generates a signed evidence certificate**. The demo notice shows an empty, labelled placeholder.

## 3. Architecture

```
source ─> ingest (frames + timestamps)
            └─> frame quality (blur, exposure)
                  └─> detector ─> tracker
                                    ├─> speed engine        (needs calibration)
                                    ├─> two-wheeler engine  (riders, helmet per head)
                                    └─> plate engine        (detect, straighten, read, vote)
                                          └─> rules engine: violation | clear | unsure
                                                └─> evidence pack ─> review ─> case ─> demo notice
```

The first release processes uploaded files, one at a time. Live streams come later.

### Replaceable interfaces

| Interface | Input → output | First implementation |
|---|---|---|
| `Detector` | frame → boxes, classes, scores | RF-DETR or D-FINE |
| `Tracker` | detections → track IDs | ByteTrack method |
| `PlateReader` | plate crop → per-position character probabilities | chosen by benchmark |
| `OwnerRegistry` | plate → owner record or none | mock file with made-up records |
| `NoticeSender` | notice → delivery status | local outbox only |

The repository ships no real implementation of `OwnerRegistry` or `NoticeSender`.

### Stack
Python 3.12, OpenCV, PyAV (for frame timestamps), PyTorch, FastAPI, SQLite, plain HTML, CSS and JavaScript served by FastAPI (replaces the earlier Streamlit choice, for control over the design), pytest. ONNX export, then TensorRT, once accuracy is acceptable. Docker at release.

Development GPU: RTX 4050 laptop, 6 GB. Start with the smallest model sizes.

## 4. Licences

Checked 2026-11-26 from repository pages and READMEs. Code and weights can carry different terms.

| Component | Code | Note |
|---|---|---|
| RF-DETR | Apache-2.0 | Atto, Femto, Pico, XL, 2XL and NAS models use Roboflow's PML 1.0. **Use Nano to Large only** |
| D-FINE | Apache-2.0 | Objects365-based checkpoints are not cleared for commercial use by the D-FINE licence. **Avoid `obj365` and `obj2coco` weights** |
| ByteTrack (original) | MIT | Weights terms not stated |
| roboflow/trackers | Apache-2.0 | Preferred tracker library; confirm it provides what we need |
| supervision | MIT | Licence text not read (link failed) |
| PARSeq | Apache-2.0 | Weights and training-data terms not stated |
| fast-plate-ocr | MIT (page sidebar) | Weights and data terms not stated |
| open-image-models | MIT | Weights and data terms not stated |
| PaddleOCR | Apache-2.0 | No separate weights terms seen; README only partly read in full |
| YOLOv5 | AGPL-3.0 | Not used in the product |

Rules:
- Our code is released under **Apache-2.0** (proposed).
- No released weight ships until its base weights and every training source are recorded in a model card.
- "Not stated" does not mean permitted. Resolve it or train a replacement.

## 5. Data

### 5.1 Tiers

| Tier | Meaning | Training released models | Redistribution |
|---|---|---|---|
| A | Clear open licence that allows our use | Yes, following its terms | As the licence allows |
| B | Research-only or non-commercial | No; separate experiments only | No |
| C | Unclear or no licence | Not used | No |
| S | Our synthetic data | Yes, if every input asset is tier A | Yes |

### 5.2 Collection rules
- Use official APIs or published downloads, and follow each site's terms and rate limits. No bypassing logins, blocks or CAPTCHAs.
- Do not download from sites whose terms forbid it.
- Do not collect names, accounts or owner details linked to plates.
- Record every item in the manifest before use. No manifest entry means the training loader rejects it.
- Keep images with faces or plates out of git and out of public releases unless the licence and a privacy review both allow it.

### 5.3 Manifest fields
`item_id, sha256, source_url, source_name, creator, licence, licence_url, collected_on, tier, session_or_video_id, camera_id, condition (day|dusk|night|rain|fog), contains_faces, contains_plates, split, notes`

### 5.4 Candidates

| Dataset | Intended use | Status |
|---|---|---|
| UVH-26 (CC BY 4.0) | Vehicle detector | Tier A candidate. Daytime only (06:00–18:00); no helmet or separate rider classes |
| RideSafe-400 | Riders, helmets, plates | Tier C until the authors state terms; ask them |
| IDD-AW | Weather robustness | Licence to check; segmentation labels |
| AI City helmet track | Helmet by rider position | Access and reuse terms to check |
| Indian plates in the wild (2021) | Plates | Licence to check |

We found no public Indian night set combining helmets, glare and plates. The search was not exhaustive.

A wider check later on 2026-11-26 is recorded in [data-sources.md](data-sources.md), which is more
current than the table above. The plan for the coming year is in [roadmap.md](roadmap.md).

### 5.5 Splits
Split by video, session and site, never by frame. Remove near-duplicates across splits. Freeze the test set before model selection and do not tune on it.

### 5.6 Real test footage
**Open.** Web video may be re-encoded, trimmed or sped up, and rarely comes with calibration or true speed.
- Plates and helmets: need real video with usage rights that allow testing.
- Speed: needs a calibrated camera and independently measured passes (for example, a GPS-logged vehicle, with GPS error recorded). **Without this, speed ships labelled "unvalidated".**

## 6. Engines

### 6.1 Plate engine
1. Detect the plate within the tracked vehicle and link it to that track.
2. Straighten the crop. Handle one-line and two-line plates.
3. Score quality: plate pixel width, sharpness, exposure, angle.
4. Read each usable crop, keeping per-position character probabilities.
5. Vote:
   - Choose the likely length, then align reads. Unaligned reads must not vote by raw position.
   - Combine as a **quality-weighted average** of log-probabilities. A sum would make confidence grow with frame count even when frames repeat the same error.
   - Rank candidates using known formats: state series (for example `MH12AB1234`) and BH series (`24BH1234AA`). The exact patterns must be checked against official rules. A strong reading that fits no format stays unchanged.
6. Output: `raw_vote`, top candidates, calibrated confidence, frames used, and `confirmed | unsure`.

Set the confirm threshold on validation data. Limit near-identical frames so a stopped vehicle does not dominate.

Baselines the voter must be compared with: sharpest single frame, highest-confidence single frame, and plain majority vote.

### 6.2 Two-wheeler engine
- Detect motorcycles, persons and heads. Associate riders with a motorcycle using position and shared motion over time, so pedestrians nearby are not counted.
- Helmet state per head: `helmet | no_helmet | unsure`. Turbans, scarves, hoods, caps and hidden heads must be in the test set.
- Rider count over the track, reported with the frames that show it. More than two riders flags possible triple riding.
- Children count as riders. Luggage must not count; include look-alike cases such as large backpacks and instrument cases.
- No inference of religion, identity, age or gender. The reviewer handles exemptions.

### 6.3 Speed engine
- Calibration: the operator marks at least four road-plane points with measured positions, plus at least one **check distance not used in the fit**.
- Use the tyre contact area, not the centre of the box, as the road position.
- Fit position against **frame timestamps** over the whole track with an outlier-resistant method. Do not assume nominal frame rate.
- Output speed with an uncertainty range and calibration ID.
- Abstain when calibration is missing or stale, the track is short, the vehicle is outside the calibrated area, or timestamps are unreliable.
- A violation is flagged only if the **lower bound** of the range exceeds the configured limit for that site and vehicle class.

Example of sensitivity: at 50 km/h a vehicle covers 20 m in 1.44 s. A one-frame error at 25 fps is about 2.8%; a 0.5 m distance error is 2.5%.

## 7. Camera check

The system reports each capability as `OK | LIMITED | OFF`, with the reason.

| Capability | Measured from |
|---|---|
| Plate reading | Plate pixel width, sharpness, angle, share of tracks with a usable crop |
| Rider count | Overlap between riders, visibility over the track |
| Helmet | Head pixel size, occlusion, blur |
| Speed | Calibration present, check-distance error, timestamp quality |

Thresholds come from validation experiments; none are fixed yet. The check cannot detect every failure, such as riders who are fully hidden in all frames.

Supported angles are stated as a **tested range**. We do not claim any-angle operation.

## 8. Cases, review and notices

### 8.1 Evidence pack
- Case ID, violation type, legal provision (as a reference for the reviewer)
- Source file hash, original frames, a short clip, annotated copies
- Date, time and place, with where each came from (device, file metadata, or typed by operator)
- Measurement: speed and range, rider count, or helmet state
- Raw plate reads, vote result, confidence
- Software, model and calibration versions
- Review history

A hash shows whether a file changed after hashing. It does not prove the footage was authentic before that.

If time or place is unknown, the case cannot produce a demo notice.

### 8.2 States
```
pending_review ─> rejected
               └> approved ─> notice_drafted ─> sent_to_demo_outbox
                                                   └> disputed ─> upheld | withdrawn
```
- Only a reviewer can approve. There is no auto-approve setting.
- A reviewer may correct the plate; the original reading is kept.
- Rejections need a reason code. These feed error analysis.
- The audit log is append-only.
- Corrections are used for training only when the source's rights allow it.

### 8.3 Demo notice
Marked **"DEMO: NOT A LEGAL CHALLAN"** on every page and image. No payment link, QR code, government emblem or department branding. Owner data is made up. The outbox sends nothing outside the app. Unrelated faces and plates are blurred in the notice copy, and the reviewer confirms the blurring.

## 9. Evaluation

Report every metric separately by condition and camera angle, with sample counts and 95% confidence intervals. Use intervals that account for frames and vehicles from the same video being related.

| Area | Metrics |
|---|---|
| Detection and tracking | Precision, recall, mAP; ID switches, IDF1 |
| Plates | Exact full-plate match, character error rate; accuracy among confirmed reads; share confirmed; calibration error |
| Helmet and rider count | Per-vehicle precision, recall, F1; share unsure |
| Speed | Mean and 95th-percentile absolute error in km/h; share abstained; how often truth falls inside the range |
| End to end | Precision of the review queue; recall of true violations; time per video minute |

Percentages always include abstentions: report accuracy on confirmed cases **and** the share confirmed.

### Provisional targets
These are starting goals, not measured results. We revisit them after the first baseline, record why, and never change one after seeing the final test result.

- Plates (day, supported angles): at least 95% exact match among confirmed reads, with at least 60% of readable plates confirmed
- Violation review queue: at least 90% precision, with recall reported
- Speed (calibrated, supported setup): mean absolute error of 5 km/h or less

Sample size matters: 95% measured on 200 independent plates has an interval of roughly ±3 points. Related samples widen it.

## 10. Releases and exit gates

| Version | Deliverable | Exit gate |
|---|---|---|
| v0.0 | Repo, manifest tool, labelling guide, scoring scripts, test set | Scripts pass tests on hand-checked examples; data manifest has no tier B or C item in training |
| v0.1 | Daytime fixed-camera upload → detect, track, vote → review screen | Runs end to end on the frozen set; plate metrics published; voting compared with all three baselines. If it does not beat them, say so |
| v0.2 | Helmet and rider count; case states; demo notice | Per-condition metrics; no path sends a notice without approval (tested) |
| v0.3 | Camera check; calibration; speed | Speed error measured against independent truth, or labelled unvalidated |
| v0.4 | Night and rain | Separate night and rain results; unsupported conditions listed |
| v1.0 | Public release | Clean-machine setup works; model and data cards; limitations; privacy and security review |

## 11. Repository layout

Current modules are single files under `src/roadsentinel/`, with the web pages in `web/`. A module
becomes a folder when it outgrows one file. See the README. Videos, images, weights and secrets stay
out of git.

**Progress on 2026-11-26:** v0.0 is partly done: manifest checks and scoring metrics exist with
tests. The labelling guide and test set do not. Plate voting logic (v0.1), case states and the demo
notice (v0.2) were built early on synthetic data; neither version's exit gate is met. Cluster-aware
intervals are available as `metrics.cluster_bootstrap`; the summary scoring functions report
Wilson intervals, which assume independent samples. Video upload, a D-FINE ONNX adapter, a
simplified ByteTrack-style tracker and an analysis page were added the same day, tested only with
generated video and a test-only detector. They use OpenCV for decoding; PyAV is still needed before
speed work. The installed PyTorch and ONNX Runtime run on the CPU, so GPU setup is outstanding.
The D-FINE small COCO model was then downloaded and run on a clip made from one portrait photo
(about 425 ms per frame for the model alone with 6 threads on an i5-13420H). It has not been run on
traffic video at that point. Later the same day it was run on two Bengaluru clips from a panning
camera, and a vehicle benchmark gave a first baseline on 200 UVH-26 images
([bench-vehicles.md](bench-vehicles.md)). IISc's UVH-26-trained RT-DETRv2-S was then run through an
experimental converter. Its much higher score is on the split used to validate it, so it is not a
test result, and UVH-26 validation cannot serve as a test set for such models. The converted model's
own licence remains unresolved. Detection and tracking metrics, plate
calibration error and unaligned-read alignment are not implemented (reads of other lengths are
skipped). Cases do not yet carry evidence files or file hashes of footage.

**Progress on 2026-11-28:** rider checks on real video, evidence-backed review cases and a saved
case store were added (that note was removed with the feature). Counting person boxes does not detect
triple riding reliably. No exit gate is met.

## 12. Risks

| Risk | Response |
|---|---|
| Not enough rights-cleared data | Start licence checks first; contact dataset authors; synthetic plates; narrow the claim |
| No speed ground truth | Ship speed as unvalidated |
| Poor night footage | Document camera needs (short exposure, infrared); abstain |
| Reviewers approve without looking | Show raw evidence and uncertainty; require an explicit choice; audit samples |
| Misuse for surveillance | No face recognition or movement history; limit lookup and export; state permitted use. An open licence cannot enforce this |
| Two-person capacity | One release at a time; no new feature before the current gate |

## 13. Open questions

1. Weekly hours and deadline?
2. Can we get short real clips from a permitted fixed viewpoint? Any access to measured speed passes?
3. Apache-2.0 for our code?
4. Where can we obtain the 28 Oct 2025 SOP text?
5. Who can review the legal and privacy points before any real-world pilot?

## Sources
1. [TeamLease RegTech summary of Rule 167A](https://teamleaseregtech.com/updates/article/23530/central-motor-vehicles-seventeenth-amendment-rules-2021/) (reproduces a state amendment text in part)
2. [Indian Bureaucracy, reproducing the ministry's PIB update on G.S.R. 575(E), 11 Aug 2021](https://www.indianbureaucracy.com/morth-notification-for-electronic-monitoring-enforcement-of-road-safety/)
3. [Free Press Journal (PTI) report](https://www.freepressjournal.in/business/state-agencies-now-require-to-send-traffic-violation-notice-within-15-days)
4. [Supreme Court order](https://api.sci.gov.in/supremecourt/2012/20376/20376_2012_6_301_74787_Order_28-Sep-2026.pdf), paragraph 5. The AI wording in paragraph 11 is an applicant's suggestion to be taken into consideration
5. [PIB document on DPDP Rules](https://static.pib.gov.in/WriteReadData/specificdocs/documents/2025/nov/doc20251117695301.pdf) (seen through a search summary)

Licence sources: the GitHub repositories of each component in section 4. Dataset links: [UVH-26](https://huggingface.co/datasets/iisc-aim/UVH-26), [DashCop](https://github.com/dash-cop/DashCop), [IDD-AW](https://arxiv.org/abs/2311.14459), [AI City](https://arxiv.org/html/2404.09432v1), [Indian plates](https://arxiv.org/pdf/2111.06054v1).
