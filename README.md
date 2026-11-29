# SeaMM

SeaMM pretrains encoders for satellite image time series by treating each **season as a modality**.
Per-acquisition stems (AlexNet, ResNet or a small ViT) encode every acquisition, the acquisitions of each
season are pooled into one feature map (an L-TAE per stem with `model.slot_pool=ltae`, or a mean), and a
fusion transformer works over the four season slots (summer, autumn, winter, spring). A CoMM-style
objective (alignment plus a regularizer: CR, Mix or ReMM) is applied to the embeddings of subsets of
modalities: seasons (`model.group_axis=season`), sensors (`sensor`) or every season of every sensor
(`season_sensor`). Masks without data in a sample are left out of the loss.

The repository also evaluates reference foundation models (CROMA, TerraMind, DOFA, AnySat, MAESTRO),
frozen and fine-tuned, with the same downstream protocol.

## Environment

```sh
conda env create -f environment.yml
conda activate SeaMM
export PYTHONPATH=$PWD   # from the repository root
```

Storage roots (`configs/paths/default.yaml`):
- datasets: `$SEAMM_DATA`, default `$HOME/workspace/datasets`;
- reference model weights: `$SEAMM_WEIGHTS`, default `$HOME/workspace/models`;
- outputs: `$SEAMM_OUTPUT`, default `results/`.

The SLURM launchers source `scripts/env.sh`, which activates the conda env `$SEAMM_ENV` (default `SeaMM`)
and sets these variables. Machine-specific settings go in `scripts/env.local.sh` (not tracked), e.g.:

```sh
CONDA_ROOT=$HOME/miniconda3
SEAMM_ENV=myenv
SEAMM_DATA=/data/sits
```

## Layout

```
configs/            Hydra configs (pretrain.yaml and train.yaml are the entry configs)
seamm/
  run.py            entry point for pretraining and downstream (one process or torchrun)
  data/             seasons, preprocessing ops, collate, datasets
  models/           SeasonalMM, L-TAE, single-sensor ViT + L-TAE
  models/gfm/       reference foundation models (CROMA, TerraMind, DOFA, AnySat, MAESTRO)
  methods/          CR, Mix and ReMM objectives (and their -Cross / DCL variants), LeJEPA
  decoders/         UperNet, per-date decoder, linear probes, classification heads
  engine/           pretrainer, downstream trainer, evaluator, optimizers and schedulers, checkpoints
scripts/            SLURM launchers and env.sh
tools/              dataset and weight downloads, season-composite cache, dataset statistics
```

An experiment directory holds `config.yaml`, `train.log` and `best.pth`, plus `last.pth` while a run can
still be resumed. Pretraining also writes `encoder.pth` (the input of downstream runs) and `COMPLETED`;
downstream runs write `test_metrics.json`.

## Data and weights

Loaders never download on their own:
- GEO-Bench-2 (PASTIS, BEN-v2, So2Sat, CloudSEN12, KuroSiwo): `tools/download_geobench2.py`, from the official
  `aialliance/<name>` Hugging Face repos;
- CropTypeMapping South Sudan (the SustainBench / PANGAEA release): `tools/download_croptype.py`;
- reference model weights: `tools/download_weights.py croma_base terramind_base dofa_base anysat maestro_flairhub`;
- season composites (`dataset=<name>_cached`): `tools/composite_cache.py --dataset <name>`.

## Pretraining

`batch_size` is per GPU. The defaults stream SSL4EO-S12 v1.1 with ReMM over the 15 season masks.

```sh
python -m seamm.run --config-name=pretrain method=cr            # also cr_cross, cr_dcl, mix, remm, ...
python -m seamm.run --config-name=pretrain method=remm method/masks=comm model/fusion=vit_t
torchrun --nproc_per_node=2 -m seamm.run --config-name=pretrain method=remm batch_size=128
python -m seamm.run --config-name=pretrain exp_dir=results/<run> resume=true   # continue a run
```

## Downstream

The model overrides must match the pretraining run. `temporal` sets how a series reaches the model:

| `temporal` | input |
|---|---|
| `pangaea6` | 6 dates with every season of the series at least once, S1 paired with the S2 dates |
| `season_composite` | one composite per season and sensor (S2 geometric median, S1 median) |
| `per_date` / `per_date_all` | n evenly spaced / all dates, for `decoder=per_date_upernet` |
| `native_all` | every date of every sensor |
| `season_frames`, `single_date`, `fixed_slot`, `date_slot` | frames per season, the middle date, a fixed / dated season slot |

```sh
ENC=results/<run>/encoder.pth
python -m seamm.run --config-name=train dataset=gb2_pastis temporal=pangaea6 model.slot_pool=ltae pretrained=$ENC
python -m seamm.run --config-name=train dataset=gb2_pastis temporal=pangaea6 pretrained=$ENC \
    finetune=true unfreeze_at=0.2 lr_scheduler=plateau   # OlmoEarth fine-tuning recipe
```

`finetune=false` (default) trains only the decoder; `finetune=true` also trains the encoder, frozen for the
first `unfreeze_at` epochs (an epoch or a fraction). The best validation checkpoint is scored on test;
`test_metrics.json` keeps its validation score (`val_best`) for model selection.

Segmentation images are resized to the encoder input (`preprocessing=seg_default`), or, when they are larger
(CloudSEN12, 512 px), cropped to it in training and scored with a sliding window at full resolution
(`preprocessing=seg_crop`, PANGAEA's protocol; `task.evaluator.tile_size` follows `model.input_size`).

## Reference foundation models

`model=<name>`, behind the same interface as SeasonalMM and the same decoders:

| `model` | encoder | time series |
|---|---|---|
| `croma_base` | CROMA, ViT-B (joint S1 + S2; one ViT on single-sensor data) | each date encoded alone, dates aggregated by an L-TAE |
| `terramind_base` | TerraMind v1, ViT-B | each date encoded alone, dates aggregated by an L-TAE |
| `dofa_base` | DOFA, ViT-B | each date encoded alone, dates aggregated by an L-TAE |
| `anysat` | AnySat (base) | native |
| `maestro_flairhub` | MAESTRO, FLAIR-HUB pretraining (base) | native |

## Experiments (SLURM)

Submit from the repository root with a real `--comment` (the launchers refuse the placeholder). Logs go to
`slurm_out/`. `scripts/run_insitu.sh` (SeaMM) and `scripts/run_gfm.sh` (reference models) list their options
at the top; both run the 6-date and composite inputs (`INPUTS`), frozen probing (`PROBE_LRS`) and fine-tuning
(`LRS`), and resume with `RESUME=1`.

```sh
# SeaMM: pretraining + probing, then fine-tuning and the same architecture from scratch
INPUTS="pangaea6 composites" PARALLEL=2 sbatch --cpus-per-task=32 --mem=240G --comment="..." scripts/run_insitu.sh
STAGES="finetune scratch" INPUTS="pangaea6 composites" PARALLEL=6 sbatch --cpus-per-task=32 --mem=240G \
    --comment="..." scripts/run_insitu.sh
# Reference models: probing + fine-tuning
MODELS=croma_base INPUTS="pangaea6 composites" PARALLEL=4 sbatch --cpus-per-task=32 --mem=240G \
    --comment="..." scripts/run_gfm.sh
# Downloads and composite caches (CPU)
sbatch --comment="..." scripts/download_geobench2.sbatch pastis benv2 so2sat cloudsen12 kuro_siwo
sbatch --comment="..." scripts/download_croptype.sbatch --country southsudan
sbatch --comment="..." scripts/download_weights.sbatch croma_base terramind_base dofa_base anysat maestro_flairhub
sbatch --comment="..." scripts/composite_cache.sbatch --dataset croptype_ss
```

`scripts/pretrain.sbatch`, `scripts/finetune.sbatch` and `scripts/run_pretrain_remm.sh` run single
pretraining / downstream jobs with Hydra overrides as arguments.

## License

GPL-3.0 (see `LICENSE`). Code adapted from other projects keeps an attribution line at the top of the
file: CROMA, DOFA, AnySat, vit-pytorch and L-TAE (MIT), TerraMind and MAESTRO (Apache-2.0).
