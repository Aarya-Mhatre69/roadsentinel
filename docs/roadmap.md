# One-year roadmap

> **Scope change, 2026-11-28.** The project now does one thing first: list each vehicle in a video
> and read its number plate (see the [README](../README.md)). The violation, review and notice parts
> below were removed from the code. This document is kept as the longer-term plan.

Status: **proposal** · written 2026-11-26 · covers December 2026 to November 2027.
Dates assume a steady part-time pace. Weekly hours are not known yet, so treat them as an order of
work with target months. Technical detail and release gates are in [design-spec.md](design-spec.md).

## Goal

A reference that someone can clone, run, measure their own system against, and build on.

A search on 2026-11-26 turned up many repositories that list helmet, triple-riding and plate
features (it was not exhaustive, and we did not test them). Our difference is meant to be:

1. **Numbers anyone can reproduce** with one command, on data they can legally get.
2. **A checked record of sources** ([data-sources.md](data-sources.md)), including what not to use.
3. **Honest behaviour**: it abstains, a person decides, and limits are written down.
4. **Replaceable parts**: bring your own detector, tracker or plate reader and get scored.

Stars and forks cannot be promised. These are the things we control.

## RoadSentinel Bench

| Track | Question | Data | State |
|---|---|---|---|
| A. Vehicles | How well are Indian vehicles found in traffic-camera images? | UVH-26 validation (CC BY 4.0), later BMD-45 | Scorer and sample baseline built; **no independent test set for UVH-26-trained models** ([why](bench-vehicles.md#independence)) |
| B. Plates | Does voting over frames beat one frame? | Video with plate truth that we may share | No suitable set found; must be created |
| C. Riders and helmets | Are rider count and helmet use right per motorcycle track? | Tracks with truth; HELMET is a lead (Myanmar, licence unconfirmed) | No cleared Indian set found |
| D. Speed | How far is the estimate from a measured speed? | Calibrated camera with independent truth | No cleared set found |
| E. Night and rain | How much does each track lose? | Real night and rain items for A to D | Leads need access or terms |

The search behind this table was not exhaustive.

### Rules
- Every result names the code version, model file hash, data revision and class mapping.
- Report sample counts, confidence intervals and the share abstained.
- A quick subset is chosen by a fixed, published rule, never by looking at results. Headline results
  use the full split.
- Split by video, camera and site. Check near-duplicates, including between UVH-26 and BMD-45,
  which both come from Bengaluru traffic cameras.
- UVH-26 validation labels are public, so anyone can tune on them, and IISc used the split for
  validation. It is a development set, not a test set. Say so next to the results.
  A set we create keeps its test labels private. Track A needs one, from cameras that no training
  data used.
- Auto-rickshaws count. A model with no class for them scores a miss, not an excuse.

### Track A, first version
Score vehicle finding without class first, then four groups: two-wheeler, three-wheeler, car-like
and heavy. Write down how all 14 source classes map to the groups, including the unclear ones
(LCV, van, tempo traveller, other), before running any model. Compare the current COCO D-FINE-S
model with IISc's RT-DETRv2 models trained on UVH-26.

## Architecture people can build on

```
sources.json ─> verified fetch ─> manifest ─> adapters ─> engines ─> evidence ─> review
                                     │                        │
                                     └──── bench runner <─────┘ ─> result file ─> results table
```

- **Adapters:** `Detector`, `Tracker`, `PlateReader`. Each is a small interface with one reference
  implementation and a contract test a contributor can run.
- **Result file:** versioned JSON holding predictions, settings and hashes. The scorer reads only
  this, so a system written in any framework can be scored.
- **No weights or footage in git.** Each source is listed with its terms, and pinned files are
  checked by size and hash.

Built today: the source catalogue and verified fetch, the manifest, scoring functions, the detector
interface, the tracker, voting and review, and for vehicles only the bench runner, result file and
scorer. Not built: contract tests.

## Plan

| Target | Deliverable | Done when |
|---|---|---|
| Dec 2026 | **Foundation:** licence chosen, git repository, automated tests on each change, clean-machine setup | A fresh clone installs and passes tests by following the README only |
| Jan 2027 | **Bench A:** class mapping, result file, scorer, first baselines | Someone else can reproduce the published numbers |
| Feb 2027 | **Detector:** fine-tune an Apache-2.0 model on UVH-26 training data | Compared on the same validation set, with a model card, better or not |
| Mar–Apr 2027 | **Plates:** detector, reader, voting on real video; labelling guide | Voting compared with three single-frame and majority baselines on real tracks |
| May–Jun 2027 | **Riders and helmets** | Per-track results on data whose terms allow it, with abstentions |
| Jul 2027 | **Camera check and speed** | Error measured against independent truth, or labelled unvalidated |
| Aug–Sep 2027 | **Night and rain** | Reported separately; unsupported conditions listed |
| Oct 2027 | **Contributor release:** contract tests, "add your model" guide, good first issues, demo video | An outside adapter can be added without editing the core |
| Nov 2027 | **v1.0** with a short technical report | Release gates in the design spec are met or the gaps are stated |

If time runs short, cut from the bottom of the engine list (night, then speed). Do not cut the
foundation or the bench.

## Update 2026-11-28
Rider checks were built early. The first run on real footage showed that counting person boxes
misses riders (that note was removed with the feature). The likely next step for both rider count and
helmets is a rider-head detector, which needs data we are allowed to train on.

## What blocks us

| Blocker | Needed from | Blocks |
|---|---|---|
| Licence choice (Apache-2.0 proposed) | Project owner | Public release and reuse |
| Permission to download test data and clips | Project owner, per download | Bench A, real-video check |
| A way to record footage, with permission | Project owner | Plate, rider and speed test sets |
| Measured speed passes | Project owner or a partner | Any speed claim |
| Terms for RideSafe-400, IDD-AW | Ask the authors | Using them |
| Privacy and legal review before sharing frames with faces or plates | A qualified person | Publishing our own test set |
| GPU software on the RTX 4050 (6 GB), or rented or free cloud GPUs | Both of us | Training |

## How we will know it is useful
Count things that show use: successful runs reported by other people, outside issues and pull
requests, results submitted for another model, and citations. Stars are welcome but do not show
that anything works.
