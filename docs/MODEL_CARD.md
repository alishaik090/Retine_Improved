# Model card: retinal vessel segmentation

## Intended use

This service accepts a retinal fundus image and returns a binary vessel-segmentation mask from a compatible ResNet18 U-Net or compact U-Net checkpoint. It is a research and engineering component only. It must not be used for diagnosis, screening, triage, treatment decisions, or any unsupervised clinical workflow.

## What is delivered

- A FastAPI inference service, checkpoint-compatible model definitions, preprocessing, postprocessing, structured logs, container configuration, and offline metric verification.
- No disease classifier, EfficientNet model, UI, training script, local `artifacts/` directory, or DRIVE dataset.
- Model weights are excluded from ordinary source control and may arrive through Git LFS or a controlled release. A clone that lacks its LFS assets has only a small text pointer, which is not a usable checkpoint. Verify the checkpoint's SHA-256 before use.

## Input and output

Inputs are decoded as RGB images, resized with `cv2.INTER_AREA` to the checkpoint's recorded training size, scaled to `[0, 1]`, and normalized inside the ResNet model. The endpoint returns a base64 PNG vessel mask restored to the input width and height. Vessel fraction and mean vessel probability are computed over an estimated retinal field of view, excluding a black background border where detected.

The endpoint's `mean_vessel_probability` is an average segmentation score, not a calibrated confidence or disease likelihood.

## Known evidence and limitations

The inherited evaluation JSON records Dice `0.7217`, IoU `0.5646`, precision `0.7541`, recall `0.6957`, specificity `0.9652`, and pixel accuracy `0.9277`. Those values come from a deterministic 60/20/20 split of only the 20 manually labelled DRIVE training images, with four held-out images. The threshold was selected on four validation images. This is a highly uncertain internal result, not the hidden DRIVE benchmark and not evidence of clinical performance.

Retinal images have varying cameras, resolutions, disease characteristics, field-of-view shapes, ethnicities, and acquisition artefacts. No external validation, subgroup analysis, calibration study, clinical study, or regulatory evaluation is supplied. The inference service cannot compensate for a model trained on insufficient or mismatched data.

## Recommended next experiment

Use only appropriately licensed datasets and pre-register a split protocol. Train and evaluate five patient-independent folds over the labelled images, report mean and standard deviation for Dice, IoU, ROC-AUC, and clDice, and reserve an untouched external test dataset. Use 512px or full-resolution patches, fundus-appropriate flips/rotations/brightness/contrast augmentation, and verify whether green-channel CLAHE improves validation metrics. Store the chosen threshold, architecture, image size, data provenance, and training version inside the checkpoint.

## Operational safeguards

Only use checkpoints from a trusted release location with a SHA-256 checksum. The loader uses `weights_only=True`, rejects invalid checkpoint structures, and leaves the service unhealthy on load failure. Deploy behind TLS, restrict the network, set `API_KEY`, rate-limit at the gateway, keep images out of logs, and define retention, consent, and incident-response policies before handling real images.
