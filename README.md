# Wearable Sensor Exercise Recognition

Real-time system that evaluates whether a rehabilitation exercise is being
performed correctly, using accelerometer, gyroscope and magnetometer data
streamed live from the Phyphox app. Streamlit interface for live feedback.

## Local setup

Install the dependencies in an environment compatible with your PyTorch/CUDA
setup, then copy `.env.example` to `.env`. Configure `PHYPHOX_BASE_URL` for the
phone running Phyphox. Set `GMAIL_USER`, `GMAIL_APP_PASSWORD`, and
`CLINICIAN_EMAIL` only if report email is needed. Keep `.env` and
`.streamlit/secrets.toml` local; they are ignored by Git.

The training pipeline reads `data/processed_data.csv`. Recreate it by running
the original `notebooks/preprocessing.ipynb` with `notebooks/` as the working
directory and keeping its recorded idle-boundary handling. Install
`requirements.txt` in a PyTorch-compatible environment, then run
`python python/training.py` from the project root. Training uses the existing
fixed `s2` holdout, architecture, and hyperparameters. New checkpoints are written to
`experiments/training/fold_results.pth` by default, so the historical
`fold_results.pth` is not overwritten. Set `MODEL_CHECKPOINT_PATH` in `.env` to
the new checkpoint before starting the application:

```powershell
streamlit run python/app_cnn.py
```

The legacy `python/app.py` uses a different model input layout and checkpoint.
`python/app_cnn.py` is the live application paired with
`python/model_inference.py`.

## Training and sensor masking

Training normalizes sequential and profile inputs with training-fold statistics
only and saves those statistics with each new checkpoint. Live inference uses
the saved values and represents absent sensor channels as zeros after
normalization, matching the training input convention. The preserved historical
checkpoint predates saved normalization statistics. The updated live application
defaults to `models/corrected_mask/cnn_s2.pth`. The root `fold_results.pth` is
the historical checkpoint with aggregate metrics retained and per-repetition
predictions/labels removed; an exact private copy is kept in the local data
backup. If you train another checkpoint, set
`MODEL_CHECKPOINT_PATH` to its path.

The training pipeline retains the existing most-active-sensor augmentation,
with masking applied to every training example. Removing the augmentation is
not equivalent to the original training procedure: the old code doubled the
training set, from 957 to 1,914 examples in the reconstructed `s2` run, and
therefore used 60 rather than 30 batches per epoch at batch size 32. The old
early return produced one partially masked example and 956 all-zero sequence
examples in the augmented half. Its repeated labels and profile/exercise
features still contributed to training. Each class remains equally represented
(319 to 638 examples per class), so relative class proportions do not change;
however, the sensor input distribution and number of optimizer updates do.
Removing it therefore changes the effective training procedure. The corrected
per-example masking is retained; the original checkpoint and reported results
have not been changed.

Training uses one held-out subject (`s2`), not leave-one-subject-out
cross-validation. The committed historical checkpoint and reported results
remain the original project results.
