# CREMA-D revision: core training implementation and checkpoint selection

This repository provides the core training implementation, fixed C/E configurations, dataset partitions, and five-seed checkpoint-selection summaries for the CREMA-D revision experiments. The conditions are `C_gate` (SAT off) and `E_gate_SAT_noCB` (SAT on), with training seeds **13, 42, 2026, 7, 2027**. Seeds 7 and 2027 were added after inspecting the original three-seed results.

**Release scope:** core training and validation. The latest manuscript **Table 3 final-evaluation implementation and outputs are not part of this release**. The checkpoint-selection summaries must not be substituted for that final evaluation.

## Repository organization

The root-level revision implementation is the code intended for the revised CREMA-D experiments. The existing `CREMA-D/`, `CASIA/`, and `IEMOCAP/` directories are retained as legacy implementations. They should not be used as the configuration reference for the revised five-seed CREMA-D experiments.

## Files

| Path | Purpose |
|---|---|
| `ser_revision/` | Model, loss, data loading, SER/probe partitions, independent identity probes, validation selection and shared utilities |
| `prepare_cremad_revision.py` | Prepare the CREMA-D manifest and aligned 45-D handcrafted feature cache |
| `run_cremad_revision.py` | Original main trainer entry |
| `launch_validation.py` | New path/configuration wrapper for the unchanged trainer; starts fresh processes with the recorded deterministic runtime settings |
| `configs/` | Two public configurations derived from the original records, explicitly identifying the effective SAT switches |
| `data_splits/` | Shared manifest, SER split, probe split and traditional-feature scaler |
| `records/best_epochs.csv` | Validation-selected epoch for every main model |
| `requirements.txt` | Software dependencies for the core training implementation |

The full per-run histories, results files, environment records, and archive verification utilities are not included in this release. The released checkpoint-selection CSV is a summary, not a substitute for the original run logs.



## C/E settings and model selection

Both conditions use extraTRF, external hidden-state masking, gated fusion, 30 epochs, batch size 16, gradient accumulation 2, backbone LR 1e-5, head LR 5e-4, and fine-tuning of the last two backbone Transformer layers. Audio is resampled to 16 kHz and clipped to at most 3 seconds.

| Setting | C_gate | E_gate_SAT_noCB |
|---|---|---|
| Actual model `experiment.sat` | **false** | **true** |
| Speaker objective | inactive | speaker CE with weight 1 from epoch 1 |
| Encoder adversarial gradient | inactive | 8-epoch warm-up; reversal ramps to alpha 0.01 |
| Recorded schedule argument | decoupled | decoupled |

The original C arguments contain alpha 0.01 and lambda 1, but those values do not activate SAT when `experiment.sat=false`. The public configurations separately specify the effective switches. These records are not the legacy alpha 0.02 / lambda 0.003 experiment.

The main checkpoint is selected by the highest **SER validation emotion UAR**; the earliest epoch breaks ties. Independent identity probes use a frozen encoder, linear and MLP heads, initialization seeds 101/202/303, at most 100 epochs, and patience 15. Probe scaling is fitted on probe TRAIN only; probe weights are selected by probe validation UAR.

| Training seed | C_gate best epoch | E_gate best epoch |
|---|---:|---:|
| 13 | 23 | 30 |
| 42 | 28 | 25 |
| 2026 | 27 | 24 |
| 7 | 28 | 30 |
| 2027 | 26 | 22 |

## Data partitions

The ten original copies of the four files in `data_splits/` are byte-identical. The manifest contains 7,442 utterances. SER TRAIN/VAL/TEST contain 5,000/890/1,552 utterances from 61/11/19 disjoint speakers. Identity probes partition the 5,000 SER training utterances into 3,048/976/976 train/validation/test utterances, each containing the same 61 training identities.

**All ten archived runs have `test_evaluations=0`.** Their emotion results use SER validation data; their identity results use probe validation utterances. They did not score either test partition. Initialization seeds are averaged within each trained encoder; across-encoder variability refers to training seeds. A separate seed13 repeatability run is not included as a research seed.

## Environment and inputs

The records identify Python 3.10.22, PyTorch 2.14.1+cu126, Transformers 4.57.1, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2, librosa 0.11.0, soundfile 0.13.1, and safetensors 0.8.0. Runtime records specify CUDA 12.6, cuDNN 91002, RTX 4090, deterministic algorithms, math SDPA, and TF32 disabled.


Obtain the CREMA-D audio and matching local wav2vec 2.0 backbone separately. The expected hashes of `config.json` and `pytorch_model.bin` are recorded in the configurations. Prepare features using:

```bash
python prepare_cremad_revision.py \
  --wav-root /path/to/AudioWAV \
  --out-dir /path/to/cremad_prepared
```

The released manifest records audio hashes and labels. The feature bundle aligns samples by ID. Traditional normalization is fitted on SER TRAIN only.
