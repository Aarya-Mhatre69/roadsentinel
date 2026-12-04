# Data for improving the plate reader

Checked 2026-11-29. The search was not exhaustive. Per-source records are in
[data-sources.md](data-sources.md). This is an engineering record, not legal advice.

## Finding
**No source found has all of: real Indian plate pictures, trustworthy plate text, terms we can rely
on, and open download.**

| Source | Plate text | Why it is not ready |
|---|---|---|
| Kaggle, about 30k images (CC BY 4.0 tag) | Yes, in file names | Collected from mixed and external sources; rights cannot be checked |
| Kaggle "with labels" (CC0 tag) | Partly | Images taken from Google Images; labels partly model-made |
| Hugging Face, 1,709 rows | Yes | No licence, no origin |
| IEEE DataPort VisionPlate_ANPR (CC BY 4.0) | Described | Paid subscription; origin not stated; wording unclear. Worth asking the authors |
| Mendeley NPDS (CC BY 4.0) | Not mentioned | Boxes only; web-scraped |
| Indian Licence Plate Dataset in the wild | Yes | Authors say they cannot publish it |
| `thundarstrom` text sets | Claimed | No data files |
| DataCluster Labs | Reported for the full set | Terms conflict between sites; full set is requested from the vendor |

## What we can do instead
1. **Draw our own plates (synthetic).** Built: see [synthetic-plates.md](synthetic-plates.md). We control the licence, can make as many as needed, and can
   target the weak cases: two rows, small and soft pictures, `D`/`O`/`0`. Check the licence of every
   font and background used. Published work we found in a search summary warns that synthetic
   Indian plates alone generalise poorly to real ones.
2. **Label real crops from footage we may use.** The app already saves plate crops. A "correct this
   plate" step would turn each run into private labelled data. Crops that were never read at all
   need labels too, or the hard cases will be missing.
3. **Keep a separate test set** from different videos and places, checked by a person, never used
   for training or for choosing settings.
4. **Ask** the VisionPlate_ANPR authors about origin and terms.

## What fine-tuning needs
- A CSV with `image_path` and `plate_text` (and optionally `plate_region`), checked with the
  project's `validate-dataset` command.
- The starting weights `cct_s_v2_global.keras` (17.7 MB, from the same release as the ONNX file),
  passed with `--weights-path`.
- `pip install fast-plate-ocr[train]`, which includes Keras, TensorFlow and several other packages.
  Keras can also run on PyTorch or JAX. Whether the installed PyTorch 2.3 (CPU only) works has not
  been checked. Hardware needs are not stated on the training page. A free cloud GPU is an option;
  it means uploading plate pictures to that service.

## A licence question that fine-tuning does not remove
The reader's repository is MIT, but an earlier check found no stated terms for its published weights
or their training data. A model fine-tuned from them keeps that question. Training from scratch on
data we have rights to would avoid it, and needs much more data. Decide before releasing any weights.
