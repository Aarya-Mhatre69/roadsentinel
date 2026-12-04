# Bench A: vehicle detection

Version 0.2. The class mapping and scoring rules below were first written on 2026-11-26, **before any
model was run on this data**. Change them only with a new version number.

- **0.2** (same day): a prediction may have no group (`null`), for models that predict classes such as
  LCV. It was added after the first baseline and before the UVH-26-trained model was run. It does not
  change 0.1 scores.

## Data
UVH-26 by AIM @ IISc (CC BY 4.0), revision `59f82c57821e8a54dc40bc1f42e83909dbad0b70`, majority-vote
labels (`UVH-26-MV-Val.json`).

- **Quick sample v1:** 200 validation images, chosen by the rule recorded in
  `src/roadsentinel/uvh26_sample_v1.json`.
- **Headline results** need the full validation split. A sample result must say it is a sample.

```powershell
python -m roadsentinel.sources fetch uvh-26-sample-v1
```

## Class mapping

| UVH-26 class | Bench group |
|---|---|
| Two-wheeler, Bicycle | two_wheeler |
| Three-wheeler | three_wheeler |
| Hatchback, Sedan, SUV, MUV, Van | car_like |
| Bus, Mini-bus, Truck | heavy |
| LCV, Tempo-traveller, Other (spelled `Others` in the label file) | no group (see below) |

COCO predictions map as: motorcycle and bicycle to two_wheeler, car to car_like, bus and truck to
heavy. Person and all other classes are dropped. COCO has no three-wheeler class.

Predictions from a model trained on the UVH-26 classes use the table above. A prediction of a
no-group class counts in the any-vehicle score and in no group score.

**No group** applies to classes that fit more than one group. Those boxes count as vehicles in
the any-vehicle score. In a group score they are *ignored*: a prediction that matches one is
neither right nor wrong.

## Scores
- **Any vehicle:** is the vehicle found, whatever its class? Predictions that are not vehicles
  were already dropped.
- **Per group:** found and put in the right group.
- Average precision (AP) at overlap 0.5, and averaged over 0.5 to 0.95 in steps of 0.05, using
  101-point interpolation. At most 300 predictions per image.
- Precision and recall at overlap 0.5 and score 0.5, the score at which the tracker starts a track.
- **Recall by source class** (any vehicle, score 0.5), which shows what is missed.
- A 95% interval for any-vehicle recall that resamples whole images.

A prediction matches at most one labelled box and the other way round. Predictions are matched in
order of score.

## Reading the numbers
- The scorer is this project's own code, tested on hand-worked examples. It has **not been
  cross-checked against pycocotools**, so do not compare its AP with published COCO-style figures.
- UVH-26 labels are crowd-sourced. A correct detection of an unlabelled vehicle counts as an error.
- The labels are public, so anyone can tune on them.

## Independence
A score is a **test** score only if the model never saw the data: not for training, not for choosing
a checkpoint, threshold or setting. Every published result must say which of these applies.

**UVH-26 validation is not independent for models trained on UVH-26.** IISc's
[report](https://arxiv.org/abs/2511.02563) calls it the data used for validation, made as one split
of the UVH-26 images, and lists a best epoch per model. Treat scores of such models on it as
validation scores. We also expect the same cameras on both sides of the split; we have not checked.

## Result file
The scorer reads only a JSON result file and the label file, so a system built with any framework
can be scored.

```json
{
  "bench": "vehicles", "version": "0.2",
  "system": {"name": "...", "model_sha256": "...", "settings": {}},
  "data": {"revision": "...", "labels_sha256": "...", "sample": "uvh-26-sample-v1"},
  "images": [{"file": "100130.png", "detections": [{"box": [0, 0, 10, 10], "group": "car_like", "score": 0.9}]}]
}
```

`group` is one of the four groups, or `null`. `box` is x1, y1, x2, y2 in source-image pixels. `file` is the image file name. Every image in the
sample must be listed, even with no detections.

## First baseline (2026-11-26)

D-FINE small trained on COCO (not on Indian data), ONNX on CPU, on **quick sample v1: 200 images,
2,499 labelled vehicles**. This is a sample, not a headline result. Full scores:
[results file](results/vehicles-0.1_dfine-s-coco_uvh26-sample-v1.json).

| Score for | Labels | AP50 | AP | Precision | Recall |
|---|---|---|---|---|---|
| Any vehicle | 2,499 | 58.5% | 35.6% | 66.5% | 52.7% |
| two_wheeler | 1,204 | 33.7% | 11.0% | 58.0% | 27.5% |
| three_wheeler | 415 | 0.0% | 0.0% | none predicted | 0.0% |
| car_like | 541 | 77.0% | 60.5% | 52.5% | 88.4% |
| heavy | 180 | 56.4% | 43.2% | 33.3% | 70.0% |

Precision and recall are at score 0.5 and overlap 0.5. Any-vehicle recall has a 95% interval of
50.0% to 55.4% (resampling images). It covers sampling of these images only, not other places,
times or weather.

- Three-wheelers: the model has no such class. 57.1% were still found as some other vehicle.
- Two-wheelers are the weakest case, with 28.6% of the `Two-wheeler` source class found as any
  vehicle. Rider and helmet checks depend on them.

### Why two-wheelers are missed (exploratory)
Looked at after the scores. It explains the result and is **not** a new score or a tuned setting.
Share of the 1,175 `Two-wheeler` boxes found as any vehicle:

| Score at least | Overlap 0.5 | Overlap 0.3 |
|---|---|---|
| 0.5 | 28.6% | 40.3% |
| 0.3 | 51.2% | 71.7% |
| 0.15 | 63.3% | 86.1% |

- Many are detected with low confidence. The cost in false detections at lower scores has not been
  worked out for this table.
- Box overlap matters. In the images viewed, UVH-26 boxes a ridden two-wheeler together with its
  rider. We think COCO-trained boxes often leave the rider out, but have not measured that.
- Size matters. At score and overlap 0.5, recall was 7.8% when the box's longer side was under
  50 px, 13.7% at 50 to 100 px, 35.1% at 100 to 200 px and 42.1% above that. The model input is
  640 x 640.

Any change of score threshold must be chosen on training data, not on this sample.

Not yet done: the full validation split, a cross-check with pycocotools, an independent test set.

## IISc RT-DETRv2-S trained on UVH-26: validation score, not a test score (2026-11-26)

> **These numbers are optimistic and must not be quoted as accuracy.** The checkpoint is from epoch
> 66, the best epoch IISc lists for this model, so these images were very likely used to choose it.

Same 200 images, rules version 0.2. Weights `UVH-26-MV-RT-DETRv2-S.pth`, converted to run on the
RT-DETRv2 code in Transformers. Full scores:
[results file](results/vehicles-0.2_iisc-rtdetrv2-s-uvh26mv_uvh26-sample-v1.json).

| Score for | AP50 | AP | Precision | Recall |
|---|---|---|---|---|
| Any vehicle | 95.0% | 81.1% | 84.1% | 93.9% |
| two_wheeler | 94.9% | 78.3% | 81.1% | 92.9% |
| three_wheeler | 94.5% | 84.7% | 85.4% | 94.2% |
| car_like | 93.7% | 85.1% | 89.4% | 93.7% |
| heavy | 80.6% | 70.0% | 80.8% | 79.4% |

**IISc's own figures:** their report gives this model about 0.71 mAP50 and 0.54 mAP50:95, averaged
over classes, on a separate expert-labelled set of 400 images. (Read through an automated page
summary; check the paper before quoting.) Ours use other images, other labels and four merged
groups, so the two cannot be compared directly. The gap is a further reason not to read ours as
real-world accuracy.

**Is the conversion right?** Every weight on both sides is accounted for with matching shapes, boxes
matched the labels in the one image viewed, and the scores are high. It has not been compared output
for output with IISc's original code. Decoding keeps one class per query; IISc's script ranks every
query and class pair.

**On footage from another source** (one frame of a Bengaluru clip, by eye, no labels, score 0.5):
auto-rickshaws were marked three-wheeler and ridden two-wheelers mostly had one box including the
rider, clearly better than the COCO model on the same frame. A road sign was still marked bus, some
vehicles were missed and at least one two-wheeler box appeared to be on a person walking. One frame
shows what to test next, not how accurate the model is.

**Speed on CPU in these runs:** about 1.4 s per image, against 0.7 s for the COCO model. The runs
include image loading and used different software (PyTorch and ONNX Runtime).

**Not a replacement yet:** it has no person class, which rider counting is expected to need; the
adapter is experimental and overrides a version check; and the weight file's terms rest on the
repository's Apache-2.0 statement. To run it:

```powershell
python -m roadsentinel.sources fetch iisc-uvh-26-models
```

```powershell
python -m roadsentinel.bench run --adapter uvh-rtdetr --model models/uvh26_rtdetrv2_s/UVH-26-MV-RT-DETRv2-S.pth --out runs/uvh.json
```
