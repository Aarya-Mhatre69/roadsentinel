# Training the plate reader on a cloud GPU

**State, 2026-11-30: the notebook has not been run.** No model has been trained. Training itself may
need fixes on the first try.

## What was checked on this laptop
- Command options and the output format, against fast-plate-ocr's source at tag `v1.1.0`.
- The four pinned file hashes, against the digests of the GitHub release.
- Every notebook cell parses as Python.
- The code bundle works in a fresh Python process that sees none of the project's other source.
- A dry run of the settings, bundle, data generation and ONNX-reading code, with OpenCV standing in
  for the training library's image preparation.

**Not checked:** installing the packages, downloading in the cloud, loading the Keras weights,
training and export.

## Steps
1. On your computer, in the project folder:

```powershell
$env:PYTHONPATH="src"; python -m roadsentinel.training bundle
```

2. Open `cloud/train_plate_reader.ipynb` in [Google Colab](https://colab.research.google.com)
   (File, Upload notebook) or Kaggle, and choose a GPU runtime. Free GPU access, its limits and
   session length are set by the service and can change.
3. Run all cells **with `QUICK_TRIAL = True`**. Upload `runs/rs-training-code.zip` when asked. Its
   printed SHA-256 should match the one from step 1.
4. If every cell finishes, set `QUICK_TRIAL = False` and run again. Keep the tab open. We do not
   know yet how long it takes: it generates 30,000 plates (90,000 image files) and then trains for
   up to 30 epochs.
5. Download `result_full.zip` and unpack it outside OneDrive.
6. Compare on your computer, old reader first:

```powershell
$env:PYTHONPATH="src"; python -m roadsentinel.reader_eval --reader models\plates\cct_s_v2_global.onnx --reader PATH\TO\rs_plate_reader.onnx
```

Send back the output of any cell that fails.

## The gate before training
The training command loads starting weights with `skip_mismatch=True`, which skips anything that
does not fit without an error. The notebook first builds the model the same way and requires its
readings to match the published ONNX reader on at least 99% of the generated validation pieces. If
it stops there, the weights did not load as intended: do not remove the check.

## Settings are starting guesses
30,000 plates, batch 128, learning rate 0.0003, early stopping after 8 epochs without improvement.
None has been tuned. The training library also applies its own default image augmentation on top of
the generator's.

## Deciding whether to use the new reader
- The notebook's before-and-after scores are on generated plates from the same generator as the
  training data. They are optimistic and decide nothing.
- `reader_eval` compares both readers on real crops, read and voted as the app does. It says keep
  the old reader if the new one confirms more wrong plates, reads no more plates exactly, or gets
  more characters wrong. It also lists plates the old reader got right and the new one misses.
- The default truth file is the **development set**: 16 records, read by one reader, already used to
  choose settings. It can rule a model out. It **cannot** show that a model is better in general.
- A real decision needs new footage, with plates read and checked by a person, in the same format
  (see `reader_eval.py`), passed with `--truth`.

To try a new reader in the app, back up `models/plates/cct_s_v2_global.onnx` and put the new file in
its place under that name. The pinned fetch will then report that the file differs, as it should.

## Privacy and licence
- Only code is uploaded. No video, photograph or real plate leaves your computer.
- The published weights' own terms and training data are not stated, as far as we found. Treat a
  fine-tuned model as local-only until that is settled (see [plate-data.md](plate-data.md)).
