# Retinal vessel-segmentation inference service

A deployable FastAPI service for a retinal vessel-segmentation checkpoint. It is an API only: it does not include a UI, disease classifier, dashboard, or clinical decision support.

> Research use only. A vessel mask is not a diagnosis, triage result, or treatment recommendation.

## Improvements in this release

- Loads checkpoints with PyTorch's `weights_only=True` mode and reports invalid, truncated, and Git LFS pointer files as a degraded service instead of crashing at startup.
- Returns HTTP `503` from `/health` when weights are unavailable, so a container orchestrator does not route traffic to an unready service.
- Streams uploads under a byte limit, checks image dimensions before decoding, performs actual image decoding rather than trusting `Content-Type`, and supports an optional `X-API-Key`.
- Moves CPU/GPU inference off the async event loop, assigns every request an `X-Request-ID`, and logs request latency.
- Serves the mask at the original image dimensions. It estimates the retinal field of view so the reported vessel fraction and mean vessel probability do not include a black fundus border.
- Stores a selected threshold in new checkpoints. Legacy checkpoints retain a logged fallback to `evaluation/segmentation_metrics.json`.
- Adds FOV-aware clDice and ROC-AUC to offline verification, test coverage for malformed/oversized images, and GitHub Actions quality checks.

## Requirements and model assets

The DRIVE data are deliberately not included. Obtain the checkpoint from your organisation's controlled release store or Git LFS, verify its SHA-256 checksum, and either place it at `app/model/weights/vessel_unet_best.pt` or set an absolute `MODEL_PATH`.

A clone without its LFS assets may contain a small text pointer instead of a usable `.pt` checkpoint. This release handles that safely, but it cannot make predictions until a real checkpoint is present.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
Copy-Item .env.example .env
# Add the trusted checkpoint or update MODEL_PATH in .env.
uvicorn main:app --host 0.0.0.0 --port 8000
```

`GET /health` reports `200` only when the model has loaded. With no checkpoint it returns `503` and a `degraded` status without crashing the process. It is intentionally left unauthenticated for readiness probes; protect the deployment network as appropriate.

## API

### `POST /v1/predict`

Send one multipart `image` field. PNG, JPEG, TIFF, BMP, and WebP are accepted after their contents successfully decode. The default limits are 20 MB and 40 million pixels; configure `MAX_UPLOAD_MB` and `MAX_IMAGE_PIXELS` to suit the deployment.

```powershell
curl.exe -X POST http://127.0.0.1:8000/v1/predict `
  -H "X-API-Key: change-me" `
  -F "image=@C:\images\fundus.png"
```

When `API_KEY` is set, `X-API-Key` is required. Keep the secret in deployment secret storage, never in the repository.

```json
{
  "mean_vessel_probability": 0.42,
  "segmentation_mask": "base64-encoded PNG at the source image size",
  "processing_time_ms": 430.0,
  "model_name": "ResNet18UNet",
  "threshold": 0.65,
  "vessel_pixel_fraction": 0.18,
  "image_width": 565,
  "image_height": 584
}
```

`mean_vessel_probability` is the FOV-restricted mean output probability. It is not a calibrated confidence score or a disease probability. `segmentation_mask` is a binary PNG encoded as base64 and can be overlaid directly on the submitted image dimensions.

Set `ENABLE_TEST_TIME_AUGMENTATION=true` to average the original and horizontally flipped predictions. This can modestly improve robustness but roughly doubles inference latency; validate it for the specific checkpoint before enabling it in production.

### Generate a visual overlay

The repository does not ship a patient image as a documentation sample. Once a trusted checkpoint is configured, generate a real overlay for an image you are authorised to use:

```powershell
python scripts\generate_prediction_overlay.py C:\images\fundus.png output\fundus_overlay.png
```

The output preserves the input dimensions, with predicted vessel pixels shown in green. Do not put patient images or generated overlays in version control.

## Offline evaluation

The saved `evaluation/segmentation_metrics.json` reports Dice `0.7217` from only four held-out DRIVE images; it is not a credible clinical benchmark. Verify an available checkpoint and labelled DRIVE training directory without changing any weights:

```powershell
python -m evaluation.verify_segmentation `
  --model-path C:\models\vessel_unet_best.pt `
  --drive-dir C:\data\DRIVE `
  --metrics-path evaluation\segmentation_metrics.json
```

The verification command reports Dice, IoU, precision, recall, specificity, pixel accuracy, clDice, and ROC-AUC. A future retraining run should use pre-declared patient-independent folds (preferably five-fold cross-validation), report mean plus standard deviation, train at 512px or full-resolution patches with fundus-appropriate augmentation, and select its threshold only on validation data. Training code and labelled data are not included in this inference-only delivery, so the model card deliberately does not claim that they are.

## Docker

```powershell
Copy-Item .env.example .env
docker compose up --build
```

The image installs CPU-oriented PyTorch wheels, excludes `.env`, `.git`, model weights, and data with `.dockerignore`, and runs as an unprivileged user. It always listens on container port `8000`; `HOST_PORT` controls only the host-side mapping. Mount the trusted checkpoint read-only at `./app/model/weights` or set `MODEL_PATH` to a read-only mounted location.

## Quality checks

```powershell
ruff check .
mypy app evaluation main.py
pytest -q
```

The included GitHub Actions workflow runs the same lint, type, and test checks on pushes and pull requests.
