# Outside data, video and models

Generated from `src/roadsentinel/sources.json`. Edit that file, then run `python -m roadsentinel.sources docs docs/data-sources.md`.

Last checked: 2026-11-29. This is an engineering record, not legal advice. A licence tag does not prove the uploader owned the material. A licence marked *unconfirmed* has not been read at its source.

## Usable

### [UVH-26 (AIM @ IISc)](https://huggingface.co/datasets/iisc-aim/UVH-26)

`uvh-26` · dataset · tier A

- **Licence:** CC-BY-4.0
- **Use:** Indian vehicle detection from traffic cameras: first benchmark and detector fine-tuning
- **Notes:** 26,646 images and 14 vehicle classes per its card; about 90 GB stored, validation images 17.85 GB. Not gated. No helmet or rider classes. Earlier check: captured 06:00-18:00 only. Revision 59f82c57821e8a54dc40bc1f42e83909dbad0b70.

### [UVH-26 quick sample v1 (200 validation images)](https://huggingface.co/datasets/iisc-aim/UVH-26)

`uvh-26-sample-v1` · dataset · tier A

- **Licence:** CC-BY-4.0
- **Use:** Quick vehicle-detection check. Headline results need the full validation split
- **Notes:** AIM @ IISc. Chosen by a fixed rule recorded in uvh26_sample_v1.json. Real traffic-camera images: may show people and plates; keep out of git.

### [BMD-45 (Bengaluru Mobility Dataset)](https://huggingface.co/datasets/iisc-aim/BMD-45)

`bmd-45` · dataset · tier A

- **Licence:** CC-BY-4.0
- **Use:** Larger Indian traffic-camera vehicle detection set
- **Notes:** Card: 35,792 train and 10,194 validation images, test annotations withheld, 3,679 cameras. About 164 GB stored. Same city and camera network type as UVH-26, so check for overlap before testing a model trained on one against the other.

### [Banashankari traffic circle, Bengaluru, 2024 (two clips, by Gpkp)](https://commons.wikimedia.org/wiki/File:Banashankari_traffic_circle,_Banashankari,_Bangalore_(2024)_01.ogg)

`commons-banashankari` · video · tier A

- **Licence:** CC-BY-SA-4.0
- **Use:** Smoke test and demo on real Indian traffic. Not a benchmark: two clips from one place, no labels
- **Notes:** 1080p, 22 s and 29 s. Seen from above a traffic circle with a panning camera, so no use for speed. Many auto-rickshaws in the second clip. Credit the author and license adapted footage under the same terms. May show faces and plates: do not republish without a privacy review.

### [Traffic in Hyderabad (by Oleg Yunakov)](https://commons.wikimedia.org/wiki/File:Traffic_in_Hyderabad.webm)

`commons-hyderabad` · video · tier A

- **Licence:** CC-BY-SA-4.0
- **Use:** Higher-resolution smoke test
- **Notes:** 4K, 56 s, about 789 MB. Over the app's 500 MB upload limit. Contents not viewed yet. Same attribution, share-alike and privacy conditions.

## Local testing only

### [IISc models trained on UVH-26 (RT-DETRv2)](https://huggingface.co/iisc-aim/UVH-26)

`iisc-uvh-26-models` · model · tier C

- **Licence:** Apache-2.0 tag on the model repository
- **Use:** Baseline to compare against on UVH-26 validation images
- **Notes:** Local comparison only until each weight file's terms are checked. The model card says the underlying YOLO family is AGPL. The pinned file is RT-DETRv2-S; its checkpoint was very likely chosen using UVH-26 validation. No ONNX file seen.

### [D-FINE small, COCO, ONNX export](https://huggingface.co/onnx-community/dfine_s_coco-ONNX)

`dfine-s-coco-onnx` · model · tier C

- **Licence:** Base model states Apache-2.0; ONNX repository card showed none
- **Use:** Current general detector
- **Notes:** No auto-rickshaw class. Resolve the licence or export our own ONNX from the base model before redistributing.

### [open-image-models (plate detectors)](https://github.com/ankandrew/open-image-models)

`open-image-models` · model · tier C

- **Licence:** MIT repository; weight and training-data terms not stated in an earlier check
- **Use:** Candidate plate detector for a first baseline
- **Notes:** The release publishes no hash, so the sha256 here was recorded from our first download. The model is YOLOv9-based and the original YOLOv9 code is GPL-3.0, so keep to local testing until checked.

### [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr)

`fast-plate-ocr` · model · tier C

- **Licence:** MIT repository; weight and training-data terms not stated in an earlier check
- **Use:** Candidate plate reader for a first baseline; check that it exposes per-character probabilities
- **Notes:** Its plate config lists no India region. Gives a probability for each of 10 character slots.

## Needs action first

### [ThirdEye Labs Indian road dataset](https://huggingface.co/datasets/thirdeyelabs/indian-road-dataset)

`thirdeye-indian-road` · dataset · tier C

- **Licence:** CC-BY-4.0
- **Use:** Night, dusk and rain robustness; auto-rickshaw and rider boxes
- **Notes:** A person must sign in to Hugging Face and accept the access conditions. Page: 210 GB, dashcam in Delhi NCR (moving camera), labels machine-generated and not human-verified, so not usable as test truth.

### [IDD-AW (adverse weather)](https://iddaw.github.io/)

`idd-aw` · dataset · tier C

- **Licence:** Not stated on the dataset pages read; a search summary reports CC-BY-4.0 for the paper (unconfirmed)
- **Use:** Rain, fog and low-light robustness
- **Notes:** 5,000 image pairs with segmentation labels, driving viewpoint. Confirm data terms with IIIT Hyderabad.

### [HELMET (Lin and Siebert)](https://osf.io/4pwj8/)

`helmet-myanmar` · dataset · tier C

- **Licence:** CC-BY-4.0 reported by a search summary (unconfirmed)
- **Use:** Fixed-view motorcycle tracks with rider count, position and helmet use
- **Notes:** Recorded in Myanmar, not India. The OSF licence service returned a server error on 2026-11-26. Best lead for rider-count work.

### [Mendeley helmet sets (bmy35m25pw, j82bnw7gsr)](https://data.mendeley.com/datasets/j82bnw7gsr/1)

`mendeley-helmet` · dataset · tier C

- **Licence:** CC-BY-4.0 reported by a search summary (unconfirmed)
- **Use:** Extra helmet examples
- **Notes:** Not yet checked at the source. One is reported to cover drivers only.

### [Indian Number Plate Dataset NPDS (Mendeley)](https://data.mendeley.com/datasets/sxrnr7hwtk/1)

`mendeley-npds` · dataset · tier C

- **Licence:** CC-BY-4.0 on its page
- **Use:** Possibly plate detection; no use for reading
- **Notes:** 19,309 images including augmented copies, with boxes; plate text is not mentioned. The page says images were web-scraped, so rights need checking.

### [VisionPlate_ANPR (IEEE DataPort)](https://ieee-dataport.org/documents/visionplateanpr-indian-vehicle-classification-license-plate-detection-and-ocr-dataset)

`ieee-visionplate` · dataset · tier C

- **Licence:** CC-BY-4.0 on its page
- **Use:** Possible reading data; ask the authors
- **Notes:** Needs an IEEE DataPort subscription. The text mentions plate crops with text; the file heading says cropped character images. Image counts and who took the photos are not stated.

## Restricted: experiments only

### [BrnoCompSpeed](https://github.com/JakubSochor/BrnoCompSpeed)

`brnocompspeed` · dataset · tier B

- **Licence:** Reported non-commercial; sources conflict. No licence detected on GitHub (unconfirmed)
- **Use:** Speed-method experiments against measured speeds
- **Notes:** Access is requested from the authors. Not Indian. Never train released models on it.

### [Witvix Indian truck plate sample](https://huggingface.co/datasets/witvix/indian-truck-license-plates-sample)

`witvix-trucks` · dataset · tier B

- **Licence:** CC-BY-NC-4.0
- **Use:** Separate experiments only
- **Notes:** Non-commercial.

## Do not use

### [Kaggle 'Indian License Plate Images' (umar1103)](https://www.kaggle.com/datasets/umar1103/final-licence)

`kaggle-indian-plates` · dataset · tier C

- **Licence:** CC-BY-4.0 on its Kaggle record
- **Use:** None for a released model
- **Notes:** About 30k images with the plate as the file name, 728 MB. Its description says they come from various sources, including synthetic, real-world and other external sources. The rights to those images cannot be checked.

### [DataCluster Labs Indian number plates sample](https://huggingface.co/datasets/Dataclusterlabspvtltd/indian-number-plates-dataset)

`datacluster-plates` · dataset · tier C

- **Licence:** CC-BY-NC-ND-4.0
- **Use:** None
- **Notes:** The Hugging Face sample is non-commercial with no derivatives, while the vendor's Kaggle record says CC0. The conflict would need the vendor's written answer.

### [Indian Licence Plate Dataset in the wild](https://github.com/sanchit2843/Indian_LPR)

`indian-lpr` · dataset · tier C

- **Licence:** None detected
- **Use:** None
- **Notes:** The authors' README says they cannot make the dataset public because of legal issues.

### [thundarstrom helmet and plate datasets (and copies)](https://huggingface.co/datasets/thundarstrom/indian-license-plate-detection)

`thundarstrom-sets` · dataset · tier C

- **Licence:** Tagged CC-BY-4.0
- **Use:** None
- **Notes:** On 2026-11-26 the two original repositories listed only .gitattributes, README.md and data.yaml: no images. The plate card says it includes DashCop crops, and no licence for DashCop was confirmed. On 2026-11-29 the three text-reading repositories by the same account (OCR corpus, benchmark and synthetic) also held only a description file; the benchmark is described as DashCop crops.

### [RideSafe-400 / DashCop](https://github.com/dash-cop/DashCop)

`ridesafe-400` · dataset · tier C

- **Licence:** None detected on GitHub
- **Use:** None until the authors grant terms; ask them
- **Notes:** Closest published match for helmet and triple riding. The Hugging Face address tried on 2026-11-26 required sign-in.

### [Kaggle 'Indian License Plates with Labels' (kedarsai)](https://www.kaggle.com/datasets/kedarsai/indian-license-plates-with-labels)

`kaggle-kedarsai-plates` · dataset · tier C

- **Licence:** CC0 on its Kaggle record
- **Use:** None
- **Notes:** Its description says images were downloaded from Google Images and other sets, and labels were partly produced by a model. The uploader cannot grant rights to other people's photos.

### [indian-number-plate (zenitsu09, and a same-size copy)](https://huggingface.co/datasets/zenitsu09/indian-number-plate)

`hf-indian-number-plate-1709` · dataset · tier C

- **Licence:** None stated
- **Use:** None
- **Notes:** 1,709 rows with plate text, 5.9 MB. No licence and no description of where the images came from.

### [license-plate-text-recognition-full (sonnetechnology)](https://huggingface.co/datasets/sonnetechnology/license-plate-text-recognition-full)

`sonnet-plate-text` · dataset · tier C

- **Licence:** CC-BY-4.0 tag
- **Use:** None
- **Notes:** Not an Indian set as described, and its card says the plate text was produced by a TrOCR model, so it is not truth.
