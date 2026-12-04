# Plate test set

A score you can quote needs plates that a **person** read, from vehicles that were **never used to
choose a setting**. The development set (`data/dev_plates`) does not qualify: settings were picked on
it, and its plates were read by the same assistant that tuned the code.

## Make one

1. Analyse clips in the app, or with the pipeline, so each vehicle has its plate crops saved.
2. Collect the vehicles that have at least three crops, leaving out the development vehicles:

```powershell
python -m roadsentinel.plate_testset prepare --name delhi-v1 --result 15273441=PATH\TO\RESULT --result 15273483=PATH\TO\RESULT
```

   `items.json` lists the crops with **no model reading**. A set is never rebuilt in place.
3. Start the app (`python run.py`) and open http://127.0.0.1:8765/label. Type each plate exactly as
   printed, or choose **Can't read**. A guess makes the test wrong. Click a picture to enlarge it.
4. Score it:

```powershell
python -m roadsentinel.plate_testset score --name delhi-v1
```

The report gives exact plates, wrong characters, confirmed plates, wrong confirmations, a 95% lower
bound on how often a confirmed plate is right (Wilson), and how many plates the system confirmed that
a person could not read (those cannot be checked).

## What it measures, and what it does not

- It measures **plate reading and voting** on the crops that were found. It does not measure vehicle
  detection, plate detection or counting, which need boxes or a hand count.
- Once a set has been used to compare settings and keep the best one, it becomes development data.
  Make a new set from new footage for the next claim.
- Size matters: with 30 plates, one wrong plate moves the result by about 3 points. Seven correct
  confirmations out of seven only show that precision is probably above 65%. Around 300 correct
  confirmations in a row are needed to claim about 99%.

## delhi-v1

Made from the three development clips, after leaving out the development vehicles. It is the same
camera, place and day as the footage used for tuning, so expect it to flatter the system. A clip
from another place or camera would be a fairer test.
