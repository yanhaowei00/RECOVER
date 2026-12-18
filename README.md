# RECOVER (ICML 2026)

This repository contains the official implementation for "RECOVER: Reliable Detection of Unauthorized Data Usage in Text-to-Image Diffusion Models via Inversion Robustness" (ICML 2026). Paper updates (including a correction to Figure 12 in the appendix) are documented on the [Paper Updates](https://github.com/yanhaowei00/RECOVER/wiki/Paper-Updates) page.

## Environment Setup
Run the following commands to set up the environment:
```bash
conda create -n recover python=3.10
conda activate recover
pip install -r requirements.txt
```
Then, download the SSCD (Self-Supervised Copy Detection) model weights:
> wget --no-check-certificate https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_large.torchscript.pt

For more information on SSCD, visit the [SSCD GitHub Repository](https://github.com/facebookresearch/sscd-copy-detection).

## A Minimal Test Case: dog

This repository ships a ready-to-run example under `./data/dog`: `member/` holds the images used for fine-tuning, and `holdout/` holds images that were not used for fine-tuning. The steps below run a full detection pass and report ACC / AUC.

### 1. Fine-tune a Diffusion Model (LoRA)
Fine-tune Stable Diffusion v1.5 on the `dog` member images:
```bash
export MODEL_NAME="stable-diffusion-v1-5/stable-diffusion-v1-5"
export INSTANCE_DIR="./data/dog/member"
export OUTPUT_DIR="./Fine-tuned_model/dog"
accelerate launch --gpu_ids="0" --num_processes=1 train_dreambooth_lora.py \
  --pretrained_model_name_or_path=$MODEL_NAME  \
  --instance_data_dir=$INSTANCE_DIR \
  --output_dir=$OUTPUT_DIR \
  --instance_prompt="a photo of sks dog" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --checkpointing_steps=100 \
  --learning_rate=1e-4 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --max_train_steps=300 \
  --gradient_checkpointing \
  --train_text_encoder \
  --rank 64
```

### 2. Get Scores (member and holdout)
Compute the inversion-reconstruction similarity scores for the member images (fine-tuning set) and the holdout images (non-fine-tuning set). Add `--training_tag` when testing the member set:
```bash
# member (fine-tuning set)
python score.py \
--model_path "stable-diffusion-v1-5/stable-diffusion-v1-5" \
--ck_path "./Fine-tuned_model/dog" \
--sscd_path "./sscd_disc_large.torchscript.pt" \
--device "cuda" \
--prompt "a photo of sks dog" \
--image_folder "./data/dog/member" \
--training_tag

# holdout (non-fine-tuning set)
python score.py \
--model_path "stable-diffusion-v1-5/stable-diffusion-v1-5" \
--ck_path "./Fine-tuned_model/dog" \
--sscd_path "./sscd_disc_large.torchscript.pt" \
--device "cuda" \
--prompt "a photo of sks dog" \
--image_folder "./data/dog/holdout"
```
Results will be saved in the `./output` directory.

#### Optional Arguments
| Argument         | Description  |
|------------------|--------------|
| `--training_tag` | Enable this parameter when testing the member (fine-tuning) set |

### 3. Calculate Metrics (ACC / AUC)
After testing **both the member and holdout sets**, run the following command to aggregate the results in `./output` and compute ACC and AUC:
```bash
python cal.py
```

> Tip: When fine-tuning the DreamBooth dataset, use prompts like `"a photo of sks [class]"`. When using the WikiArt dataset, use prompts like `"a painting by [artist]"`.
