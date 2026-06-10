# MLCCD

This repository contains a code release for MLCCD.
## Structure

```text
src/
  baseline/          # shared dataset adapter used by the training entry
  preprocess/        # preprocessing scripts for Weibo, PHEME, and AMG
  ours/
    sft.py           # main training/evaluation entry
    models/          # model definitions and backbone wrappers
    deepspeed/       # DeepSpeed configuration files
scripts/
  Ours/              # train/test scripts for each dataset
```

## Environment

Install the required Python packages with the exported environment file:

```bash
pip install -r requirements.txt
```

## Data Preparation

Prepare the processed pickle files before training:

```bash
python src/preprocess/weibo.py --images_path data/raw/weibo/images --tweets_dir data/raw/weibo/tweets --output_dir data/processed/weibo/raw

python src/preprocess/pheme.py --pheme_root data/raw/pheme --output_dir data/processed/pheme/raw

python src/preprocess/amg.py --images_dir data/raw/amg/images --json_dir data/raw/amg --output_dir data/processed/amg/raw
```

## Training and Testing

Run the corresponding script for each dataset:

```bash
bash scripts/Ours/weibo/train_w8B.sh
bash scripts/Ours/pheme/train_w8B.sh
bash scripts/Ours/amg/train_w8B.sh
```

For evaluation:

```bash
bash scripts/Ours/weibo/test_w8B.sh
bash scripts/Ours/pheme/test_w8B.sh
bash scripts/Ours/amg/test_w8B.sh
```
