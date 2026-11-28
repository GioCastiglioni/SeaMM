# SeaMM

SeaMM pretrains encoders for satellite image time series by treating each **season as a
modality**. Per-acquisition stems (AlexNet, ResNet or a small ViT) feed a fusion transformer over
the four season slots (summer, autumn, winter, spring). A CoMM-style objective (alignment plus a
regularizer: CR, Mix or ReMM) is applied to the embeddings of subsets of modalities: seasons
(`model.group_axis=season`), sensors (`sensor`) or every season of every sensor (`season_sensor`). Inputs
with fewer dates or sensors only leave units empty: masks without data are left out of the loss.

The repository also evaluates frozen reference foundation models (CROMA, TerraMind, DOFA, AnySat,
MAESTRO) with the same downstream protocol.

## Environment

```sh
conda env create -f environment.yml
conda activate SeaMM
export PYTHONPATH=$PWD   # from the repository root
```

Storage roots (`configs/paths/default.yaml`), all outside the repository by default:
- datasets: `$SEAMM_DATA`, default `$HOME/workspace/datasets`;
- pretrained weights of the reference models: `$SEAMM_WEIGHTS`, default `$HOME/workspace/models`;
- outputs: `$SEAMM_OUTPUT`, default `results/` in the repository (not tracked).

The SLURM launchers source `scripts/env.sh`, which activates the conda env `$SEAMM_ENV` (default
`SeaMM`) and sets `PYTHONPATH`, `SEAMM_DATA`, `SEAMM_WEIGHTS` and `SEAMM_OUTPUT`. Machine-specific
settings go in `scripts/env.local.sh` (not tracked), which `env.sh` reads first, e.g.:

```sh
CONDA_ROOT=$HOME/miniconda3
SEAMM_ENV=myenv
SEAMM_DATA=/data/sits
```

## Layout

```
configs/            Hydra configs
  pretrain.yaml     pretraining entry config
  train.yaml        downstream entry config
  dataset/  preprocessing/  temporal/  seasons/  model/{stem,fusion}/  method/{masks,views}/
  decoder/  task/  criterion/  optimizer/  lr_scheduler/  paths/
seamm/
  run.py            single entry point (pretraining and downstream; one process or torchrun)
  data/             seasons, preprocessing ops, collate, datasets (SSL4EO webdataset, GEO-Bench-2, synthetic, downstream)
  models/           SeasonalMM (stems, fusion transformer, embeddings, projector), single-sensor ViT + L-TAE, L-TAE
  models/gfm/       frozen reference foundation models (CROMA, TerraMind, DOFA, AnySat, MAESTRO)
  methods/          ReMMMethod (CR, CR-Cross, CR-DCL, CR-DCL-Cross, Mix, Mix-Cross, ReMM, ReMM-Cross), LeJEPA
  decoders/         UperNet, per-date (PANGAEA) decoder, linear probes, classification heads
  engine/           pretrainer, downstream trainer, evaluator, optimizer and schedules, checkpoints
scripts/            SLURM launchers and env.sh
tools/              dataset and weight downloads, PASTIS composite cache, statistics, loader profiling, benchmarks
environment.yml     conda environment (SeaMM)
```

Not tracked (`.gitignore`): `results/`, `outputs/`, `multirun/`, `wandb/`, `slurm_out/`, checkpoints
(`*.pth`, `*.pt`), logs (`*.log`), `.cache/` and `scripts/env.local.sh`.

An experiment directory holds `config.yaml` (the resolved config), `train.log`, `last.pth` (full
state, for resume) and `best.pth`; pretraining also writes `encoder.pth = {model, config}`, the
input of downstream runs, and downstream runs write `test_metrics.json`. Without `exp_dir`, the
directory is named `<timestamp>_<method>_<model>_<dataset>` (pretraining) or
`<timestamp>_<decoder>-<temporal>_<model>_<dataset>` (downstream).

## Pretraining

`batch_size` is per process (per GPU). Defaults: SSL4EO-S12 v1.1 streamed from Hugging Face (or
`dataset.root_path` set to a local mirror), meteorological seasons assigned cyclically from the
dates, AlexNet stems with the `vit_s` fusion, ReMM with all 15 season masks.

```sh
# Method presets
python -m seamm.run --config-name=pretrain method=cr
python -m seamm.run --config-name=pretrain method=cr_cross     # also cr_dcl, cr_dcl_cross
python -m seamm.run --config-name=pretrain method=mix          # also mix_cross
python -m seamm.run --config-name=pretrain method=remm         # also remm_cross
# Masks, model and seasons
python -m seamm.run --config-name=pretrain method=remm method/masks=comm model/stem=resnet18 \
    model/fusion=vit_t model.fusion.depth=4 seasons=ssl4eo_reference
# LeJEPA with temporal views on the single-sensor ViT + L-TAE
python -m seamm.run --config-name=pretrain method=lejepa model=vit_ltae_s
# Several GPUs
torchrun --nproc_per_node=2 -m seamm.run --config-name=pretrain method=remm batch_size=128
# Continue a run (also after time_budget_hours stopped it)
python -m seamm.run --config-name=pretrain method=remm exp_dir=results/<run> resume=true
```

With `task.trainer.time_budget_hours=23`, a run stops cleanly before an epoch that would not fit
in a 24 h job; resubmit with the same overrides plus `exp_dir=... resume=true`.

## Downstream

The model overrides must match the pretraining run (bands, stem, fusion); the projector is dropped
automatically. `temporal` chooses how the frames of a series reach the model:

| `temporal` | input |
|---|---|
| `season_composite` | one composite per season and sensor (S2 geometric median, S1 median), the pretraining layout |
| `season_frames` | up to `max_per_slot` real acquisitions per season |
| `per_date` | n evenly spaced dates, with `decoder=per_date_upernet` (PANGAEA protocol) |
| `per_date_all` | every date, S1 paired with the nearest S2 date, with `decoder=per_date_upernet` |
| `native_all` | every date of every sensor, for models with their own temporal handling |
| `single_date` | the middle date only |
| `fixed_slot` | every frame in one season slot (single-date data with sensors as modalities) |

```sh
ENC=results/<pretraining run>/encoder.pth
python -m seamm.run --config-name=train dataset=pastis temporal=season_composite decoder=upernet pretrained=$ENC
python -m seamm.run --config-name=train dataset=pastis temporal=season_frames decoder=seg_linear pretrained=$ENC
python -m seamm.run --config-name=train dataset=pastis temporal=per_date decoder=per_date_upernet pretrained=$ENC
python -m seamm.run --config-name=train dataset=pastis temporal=single_date pretrained=$ENC finetune=true
python -m seamm.run --config-name=train dataset=bigearthnet task=multilabel preprocessing=cls_default \
    criterion=bce decoder=cls_linear temporal=single_date pretrained=$ENC
# Probe a season subset: decoder.groups=[V,I]
```

`finetune=false` (the default) freezes the encoder and trains only the decoder or head;
`finetune=true` also trains the encoder, with its lr scaled by `task.encoder_lr_scale`. The
checkpoint with the best validation score (`task.trainer.best_metric`: mIoU, macro F1 or macro
accuracy) is scored on the test split at the end of the run.

Dataset configs expect their data under `paths.data_root`; loaders never download on their own:
- GEO-Bench-2 (PASTIS, BEN-v2, So2Sat): `tools/download_geobench2.py`;
- CropTypeMapping South Sudan (S1 + S2 series, official splits, the release used by SustainBench and
  PANGAEA): `tools/download_croptype.py`, from the Source Cooperative mirror.

Season composites can be precomputed once with `tools/composite_cache.py --dataset <name>` and read with
`dataset=<name>_cached` (`gb2_pastis_cached`, `croptype_ss_cached`).

## Reference foundation models

Frozen encoders behind the same interface as SeasonalMM (`model=<name>`), so every model goes through
the same decoders (Feature2Pyramid + UperNet, or a linear head on the model's own pooled embedding).
Weights are downloaded once into `$SEAMM_WEIGHTS/<name>/`:

```sh
python tools/download_weights.py croma_base terramind_base dofa_base anysat maestro_flairhub --dest "$SEAMM_WEIGHTS"
```

| `model` | encoder | time series |
|---|---|---|
| `croma_base` | CROMA joint, ViT-B (S1 + S2 of one date) | each date encoded alone, dates aggregated by an L-TAE |
| `terramind_base` | TerraMind v1, ViT-B (S1 + S2 tokens) | each date encoded alone, dates aggregated by an L-TAE |
| `dofa_base` | DOFA, ViT-B (wavelength-conditioned, any bands) | each date encoded alone, dates aggregated by an L-TAE |
| `anysat` | AnySat (base) | native (per-pixel temporal attention, every date) |
| `maestro_flairhub` | MAESTRO, FLAIR-HUB pretraining (base) | native (dates as tokens, MAESTRO's date selection) |

`scripts/run_gfm.sh` holds the per-model settings (temporal handling, orbits, raw or normalised
inputs) for GEO-Bench-2 So2Sat, BEN-v2, PASTIS and CropTypeMapping South Sudan.

## CPU smoke

```sh
CUDA_VISIBLE_DEVICES="" python -m seamm.run --config-name=pretrain dataset=synthetic device=cpu batch_size=4 \
    num_workers=0 val_num_workers=0 model.input_size=32 model/stem=vit_stem model.stem.patch_size=8 \
    model.stem.depth=1 model/fusion=vit_t model.fusion.depth=1 method.loss.num_slices=64 task.trainer.n_epochs=1 \
    task.trainer.steps_per_epoch=2 lr_scheduler.warmup_epochs=0 exp_dir=/tmp/$USER/seamm_smoke
```

## SLURM

Submit from the repository root. Logs go to `slurm_out/` (not tracked; SLURM creates it on the first
job, or run `mkdir -p slurm_out` on clusters whose SLURM does not). Every launcher refuses to run with
the placeholder `--comment`, so always pass a real one. Extra arguments to `pretrain.sbatch` and
`finetune.sbatch` are Hydra overrides.

```sh
# Smoke test (debug QoS, 1 GPU, 1 h): a few ReMM steps on SSL4EO with vit_t, then synthetic probes
sbatch --comment="SeaMM smoke before the first pretraining" scripts/smoke_debug.sbatch
# Pretraining (2 GPUs by default; batch_size is per GPU)
sbatch -J pre_remm --comment="ReMM alexnet+vit_s on SSL4EO, 100 epochs" scripts/pretrain.sbatch \
    method=remm batch_size=128 task.trainer.n_epochs=100 task.trainer.time_budget_hours=23
# Downstream
sbatch -J pastis_remm --comment="PASTIS UperNet probe of <run>" scripts/finetune.sbatch \
    dataset=pastis pretrained=results/<run>/encoder.pth
# In-distribution CoMM (method=cr) pretraining + downstream (So2Sat, BEN-v2, PASTIS, CropTypeMapping South Sudan):
# every (season, sensor) is a modality, masks = each one alone + the full set (SETUP=variants: other modality choices)
sbatch --comment="SeaMM in-distribution CoMM, seed 0" scripts/run_insitu.sh
# Reference foundation models, downstream only (one model per job)
MODELS=croma_base sbatch --comment="CROMA-B downstream on GEO-Bench-2" scripts/run_gfm.sh
# Variant: the sensors as the modalities (each holds its four seasons), on the same season composites
SETUP=variants DATASETS="pastis_sensor croptype_ss_sensor" sbatch --comment="sensor-modality ablation" scripts/run_insitu.sh
# Several runs sharing the job's GPU (PARALLEL runs at a time; ask for more CPUs and memory)
MODELS=anysat DATASETS="so2sat benv2 croptype_ss" PARALLEL=3 sbatch --cpus-per-task=36 --mem=240G \
    --comment="AnySat downstream, three datasets on one GPU" scripts/run_gfm.sh
# Downloads (CPU only)
sbatch --comment="GEO-Bench-2 PASTIS and BEN-v2" scripts/download_debug.sbatch pastis benv2
sbatch --comment="reference model weights" scripts/download_weights.sbatch croma_base dofa_base
sbatch --comment="CropTypeMapping South Sudan" scripts/download_croptype.sbatch --country southsudan
# Season-composite cache (CPU only)
sbatch --comment="CropTypeMapping composites" scripts/composite_cache.sbatch --dataset croptype_ss
```

## License

GPL-3.0 (see `LICENSE`). Code adapted from other projects keeps an attribution line at the top of the
file: CROMA, DOFA, AnySat, vit-pytorch and L-TAE (MIT), TerraMind and MAESTRO (Apache-2.0).
