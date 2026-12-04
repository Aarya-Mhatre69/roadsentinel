# Plate reading: how it works and first results

## How a plate crop is read
The reader squeezes its input into one small fixed shape, so each crop is read in **two pieces**:

- A box less than 2.3 times as wide as it is tall is treated as **two rows** and split between them.
- A wider box is treated as **one row** and split into left and right halves at the quietest column
  near the middle. Each half then gets about twice as many input pixels per character.

If either piece reads as empty, nothing is returned. Up to 18 pictures are kept per vehicle, at
least 0.09 seconds apart.

A state-series plate is accepted only with a real state or union territory code. If the leading
reading has none, a real code the reader gave some support (at least 2% on each letter) can be
suggested. **A reading changed by a rule is never confirmed.** The code list is from general
knowledge and needs checking against the official list.

## Development set
16 records (about 15 vehicles; one appears twice), 47 saved crops. Plates were read from the
pictures by one reader, Claude, and only where every character was clear. Nobody has checked them
independently, and the reader had seen model guesses for some in earlier checks. The set stays in
`data/dev_plates/`, outside git. **Settings are chosen on it, so scores on it are not accuracy.**
It also leaves out the harder plates, which makes it flatter than real footage.

Voting over the saved crops:

| Method | Exact | Wrong characters of 157 | Confirmed | Confirmed wrongly |
|---|---|---|---|---|
| Before (two-row split only) | 4 | 29 | 1 | 0 |
| Margin of 8% at the sides, no split | 7 | 22 | 1 | 0 |
| Left and right halves, 8% margin on each | 8 | 11 | 5 | **1** (rejected for this) |
| Left and right halves | 9 | 17 | 2 | 0 |
| **App now:** halves, plus the state-code rule | **10** | **16** | 2 | 0 |

Changes to contrast, colour, sharpening and upscaling did not help enough to use.

## Full runs on three clips
Delhi clips supplied by the project owner (vertical 4K, daytime), also used for development.

| Clip | Vehicle records | Confirmed before | Confirmed now | Unsure now | Unreadable or not found | Time now |
|---|---|---|---|---|---|---|
| 1 | 32 | 0 | 2 | 6 | 24 | 77 s |
| 2 | 37 | 0 | 3 | 13 | 21 | 80 s |
| 3 | 109 | 1 | 2 | 17 | 90 | 156 s |
| Total | 178 | 1 | **7** | 36 | 135 | |

"Now" combines both changes: split reading and more pictures. "Vehicle records" are not verified
unique vehicles.

All 7 confirmed plates matched their own crops when compared by eye. All 7 are also in the
development set, so this is **not an independent check**. One is borderline: single frames disagree
on one digit, which has a mark on it, and its score is only just above the threshold of 0.60.

Pictures taken close together repeat the same mistakes, so more pictures raise the risk of a
confident wrong vote. No wrong confirmation was seen here; seven plates are too few to say how often
one would happen.

The earlier runs took 4.5, 160 and 15 minutes. These took far less. The earlier ones ran with the
disk almost full, which is a likely cause but was not proven.

## Things tried that did not help (2026-12-02)
All on the same 16-record development set, with the current reader, voting as the app does. The
set is small and was used to choose settings, so a difference of one or two plates is noise.

| Idea | Exact (of 16) | Wrong characters (of 157) | Verdict |
|---|---|---|---|
| Current method | 10 | 15 | baseline (after the layout rule below) |
| Greyscale, contrast equalisation (CLAHE), sharpening (measured earlier, against the older method that scored 4 exact and 29 wrong) | 4 | 30 to 38 | no gain; the reader was trained on colour pictures |
| Normalising brightness | not tested separately | | the reader's first layer already rescales its input (from its source code) |
| Fusing several pictures of one plate into one sharper picture | 8 to 9 | 17 to 20 | worse |
| Trimming the left edge (country strip, sticker) | 7 to 10 | 17 to 21 | worse or equal; a blue strip was found in only 5 of 47 crops |
| Averaging reads of slightly shifted or zoomed copies | 9 to 10 | 12 to 18 | not reliably better, and three to nine times the reading cost |

Fusion needs one warning. Counting the fused picture as an extra independent frame lifted
confirmations from 2 to 7. That would have been false confidence from one set of evidence. A fused
or averaged read must never count as another frame.

Greyscale could only help a reader that was trained on greyscale. The published reader cannot be
fine-tuned that way, because its first layer expects three colour channels.

## Plate-layout rule (kept)
Indian plates have a fixed layout: two letters, one or two digits, up to three letters, then four
digits (or the BH layout). When the voted reading does not fit, the rule picks the best fitting
layout, but only changes a character if the reader already gave the replacement at least 2% and
changes at most three characters. State letters must form a real code. **A changed reading is never
confirmed.** It moved wrong characters from 16 to 15 and exact plates stayed at 10: a small gain.

Most remaining mistakes are extra or missing characters and look-alike letters that the layout cannot
settle, such as `D` read as `C` or `O`.

## Two readers averaged (kept, 2026-12-02)
Other published fast-plate-ocr readers were tried alone and together on the 16-record development
set. Each reader's probabilities for one picture are averaged into **one** reading, so a picture
still counts as one piece of evidence for the voter (the pair never adds frames).

| Readers | Exact plates | Wrong characters | Confirmed | Confirmed and wrong |
|---|---|---|---|---|
| `cct_s_v2_global` (earlier choice) | 10 | 15 of 157 | 2 | 0 |
| `cct_s_v1_global` | 10 | 9 | 3 | 0 |
| `cct_xs_v2_global` | 11 | 9 | 3 | 0 |
| **`s_v1` + `xs_v2`, averaged (now used)** | **11** | **7** | **3** | **0** |
| all three, averaged | 10 | 9 to 10 | 3 to 4 | 0 |

Single pictures read exactly right: 14 of 47 before, 19 of 47 now. Averaging with `s_v2` did not help.
Cautions: this is 16 records read by eye by one person, and about 11 variants were compared, so the
choice itself is lightly tuned to this set. Treat the gain as "probably real but small", not as a
measured accuracy. If the pair is not installed, the app falls back to `cct_s_v2_global` alone.
The licence of these weights is as unclear as for the first reader.

## Speed: skip vehicles too small to read (2026-12-04)
A profile of 100 frames showed plate searching took 56% of the time, at about 49 ms a picture.
Only 81 of 1,480 searches found a plate of the 60 px needed to read it, and no plate was ever wider
than 41% of its vehicle. A picture whose vehicle is narrower than `min_plate_width / plate_share`
(60 / 0.6 = 100 px) is now not searched. Such a vehicle is reported as unreadable, "too small",
instead of "no plate found".

| Clip | Before | After | Confirmed plates |
|---|---|---|---|
| 15035729 (30 fps) | 571 s | 124 s | the same 3 |
| 15273441 (60 fps) | 2,154 s | 73 s | the same 2 |

The earlier times came from a run of three clips in one process with little free memory, so not
all of the gain comes from this change. The skip itself removes about 40% of plate searches. More
threads did not help: 8 instead of 6 was only 5 to 10% faster.

## Likely next steps (not yet tried)
1. **A bigger, independently checked truth set**, from footage that was not used to choose settings.
2. **Fine-tune the reader on Indian plates**, using plate pictures we may train on. Most remaining
   errors are on small or soft crops, and the first two letters are often misread.
3. **Better pictures:** a camera closer to the plate, or a longer lens, gives more pixels. Most
   records have no readable plate at all in these clips.
