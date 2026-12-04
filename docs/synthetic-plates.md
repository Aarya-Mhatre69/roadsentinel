# Synthetic Indian plates

`roadsentinel.synth` draws number plates with known text, to train or fine-tune a plate reader.
**No model has been trained on them yet, so we do not know whether they help.**

```powershell
python -m roadsentinel.synth --out data\synthetic\v1 --count 2000 --seed 1
```

With the package not installed, run `$env:PYTHONPATH="src"` first. Install the optional fonts with
`pip install -e ".[synth]"`; without them only our own glyphs are used.

## What it writes

| Path | Contents |
|---|---|
| `whole/`, `whole_train.csv`, `whole_val.csv` | Plate crops with `image_path,plate_text` |
| `pieces/`, `pieces_train.csv`, `pieces_val.csv` | The two pieces the app actually shows its reader, each with the text visible in it |
| `manifest.csv` | One row per image, tier S (synthetic), in `train` or `val` only |
| `generator.json` | Seed, settings, font file hashes and library versions |

The CSV columns follow the fast-plate-ocr training format. We have not run its validator on them.
Pieces are cut with the app's own splitting functions. A sample is dropped if the cut would pass
through a character, so every label matches its picture. A plate and its pieces always share one
split.

## What is varied
- State-series and BH-series numbers. Every state code appears; half the plates use `DL`, `UP` or `HR`.
- One-row and two-row layouts, with the row break after the district or inside the series letters.
- Private, commercial, electric and rental colours; the blue country strip, border, bolts and raised
  lettering.
- Tilt, perspective, exposure, shadow, grime, dirt spots, a loose or tight crop.
- Final width of 56 to 180 px, then blur, motion blur, noise and JPEG compression.

## Fonts and licences
- **Our own plate-style glyphs** (`plate_glyphs.py`), used for about half the plates. They are not an
  official typeface.
- DejaVu Sans and DejaVu Sans Bold (from matplotlib) and Bitstream Vera Bold (from reportlab), if
  those packages are installed. Their files carry the Bitstream Vera / DejaVu licence text.

Windows fonts are not used by default: their licence text speaks of creating and showing content,
and we have not established that it covers training data. `--font` adds others at your own risk.

Plate numbers are random and may by chance match a real registration. No image is a photograph.

## How close is it to real?
Looking side by side, generated plates are **cleaner, flatter and more even** than real ones. Real
plates in our clips are bent, stained, unevenly lit and use plate-specific lettering.

As a second check, the current pretrained reader read both, one crop at a time, the same way the app
does. 1,500 synthetic plates (seed 11) against the 47 crops of the private development set, measured
on 2026-11-29:

| Crops | Synthetic exact | Real exact | Synthetic wrong characters | Real wrong characters |
|---|---|---|---|---|
| All | 52.6% | 29.8% (47 crops) | 13.4% | 21.4% |
| Under 75 px | 36.0% | 17.6% (17) | 28.7% | 31.3% |
| 75 to 110 px | 43.3% | 33.3% (21) | 16.5% | 16.7% |
| 110 px and over | 66.0% | 44.4% (9) | 7.0% | 13.5% |

- **Overall, synthetic crops are easier.** Part of that is width: more of them are large.
- At similar widths below 110 px, wrong-character rates are close; exact reads are still higher.
- **The mistakes differ.** On real crops the commonest swaps include `D` read as `C`, `O` or `0`,
  and `P` as `F`. On synthetic crops they are `0` as `O`, `6` as `5`, `Q` as `0` and `L` as `1`.
  So the generator does **not** yet reproduce the reader's main real-world weakness with `D`.
- The real set is tiny and leaves out unreadable plates. These numbers show a gap; they do not
  measure realism precisely.

The generator was adjusted once, from what could be seen side by side (backgrounds, stroke weight,
raised letters, grime), before these numbers were measured. It was not tuned to the scores.

## Rules for using it
- Train and validate only. **Never put synthetic images in a test set.**
- Judge every trained model on real plates it never saw, checked by a person.
- Expect to need real examples as well. Compare training with and without them.
- Weights fine-tuned from the published reader keep the open licence question in
  [plate-data.md](plate-data.md).

## Speed and space
On this laptop, 40 plates took about 4 seconds, much of it writing files. Each plate makes three
images; 1,500 plates used roughly 20 MB. The generator refuses to start without about 500 MB free,
plus an allowance per plate. A folder inside OneDrive will also be synced: prefer a folder outside
it for large sets.
