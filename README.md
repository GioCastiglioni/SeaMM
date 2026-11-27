# SeaMM

SeaMM pretrains encoders for satellite image time series by treating each **season as a
modality**. Per-acquisition stems (AlexNet, ResNet or a small ViT) feed a fusion transformer over
the four season slots (summer, autumn, winter, spring). A CoMM-style objective (alignment plus a
regularizer: CR, Mix or ReMM) is applied to the embeddings of season subsets. Sensors (S1, S2) can
be the modalities instead (`model.group_axis=sensor`).

The contract between modules is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); design notes and
experiment rationale are in [docs/DESIGN.md](docs/DESIGN.md).

## Environment

```sh
conda env create -f environment.yml
conda activate SeaMM
export PYTHONPATH=$PWD   # from the repository root
```

Storage roots (`configs/paths/default.yaml`):
- datasets: `$SEAMM_DATA`, default `$HOME/workspace/datasets`;
- outputs: `$SEAMM_OUTPUT`, default `results/` in the repository.

The SLURM launchers source `scripts/env.sh`, which activates the conda env `$SEAMM_ENV` (default
`SeaMM`) and sets `PYTHONPATH`, `SEAMM_DATA` and `SEAMM_OUTPUT`. Machine-specific settings
(`CONDA_ROOT`, `SEAMM_ENV`, cache paths) go in `scripts/env.local.sh`, which is not tracked, e.g.:

```sh
CONDA_ROOT=$HOME/miniconda3
SEAMM_ENV=myenv
```

## Layout

```
configs/          Hydra configs
  pretrain.yaml   pretraining entry config
  train.yaml      downstream entry config
  dataset/  preprocessing/  temporal/  seasons/  model/{stem,fusion}/  method/{masks,views}/
  decoder/  task/  criterion/  optimizer/  lr_scheduler/  paths/
seamm/
  run.py          single entry point (pretraining and downstream; one process or torchrun)
  data/           seasons, preprocessing ops, collate, datasets (SSL4EO webdataset, GEO-Bench-2, synthetic, downstream)
  models/         SeasonalMM (stems, fusion transformer, embeddings, projector), single-sensor ViT + L-TAE, L-TAE
  methods/        ReMMMethod (CR, CR-Cross, CR-DCL, CR-DCL-Cross, Mix, Mix-Cross, ReMM, ReMM-Cross), LeJEPA
  decoders/       UperNet, per-date (PANGAEA) decoder, linear probes, classification heads
  engine/         pretrainer, downstream trainer, evaluator, optimizer and schedules, checkpoints
scripts/          SLURM launchers and env.sh
tools/            dataset download, PASTIS composite cache, statistics, loader profiling, benchmarks
tests/            CPU unit and end-to-end tests
```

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

Dataset configs expect their data under `paths.data_root`; loaders never download on their own.
GEO-Bench-2 datasets are fetched with `tools/download_geobench2.py`, and the PASTIS season
composites can be precomputed with `tools/gb2_pastis_cache.py` (`dataset=gb2_pastis_cached`).

## Tests

The tests run on the CPU only and are small.

```sh
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python -m pytest tests -q -p no:cacheprovider
```

`tests/test_e2e.py` runs pretraining (CR, ReMM, LeJEPA), resume, the `encoder.pth` export,
downstream segmentation, classification and multilabel runs on the synthetic dataset with tiny
models, and a two-rank torchrun run on CPU. `tests/test_configs.py` composes every method preset
with every stem and fusion preset, and every downstream dataset with every temporal option and
decoder.

A CPU smoke of the command line:

```sh
python -m seamm.run --config-name=pretrain dataset=synthetic device=cpu batch_size=4 num_workers=0 \
    val_num_workers=0 model.input_size=32 model/stem=vit_stem model.stem.patch_size=8 model.stem.depth=1 \
    model/fusion=vit_t model.fusion.depth=1 method.loss.num_slices=64 task.trainer.n_epochs=1 \
    task.trainer.steps_per_epoch=2 lr_scheduler.warmup_epochs=0 exp_dir=/tmp/$USER/seamm_smoke
```

## SLURM

Submit from the repository root; logs go to `slurm_out/`. Every launcher refuses to run with the
placeholder `--comment`, so always pass a real one. Extra arguments to `pretrain.sbatch` and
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
# In-distribution CoMM (method=cr) pretraining + downstream on GEO-Bench-2 (So2Sat, BEN-v2, PASTIS)
sbatch --comment="SeaMM in-distribution CoMM, seed 0" scripts/run_insitu.sh
```
