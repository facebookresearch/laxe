<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->

# Pretrained Models

No pretrained weights are included in this release. Download the base models from Hugging Face:

| Model | Purpose | Variable |
|---|---|---|
| [`nvidia/Cosmos3-Nano`](https://huggingface.co/nvidia/Cosmos3-Nano) (converted to DCP below) | Codec warm start | `BASE_CHECKPOINT_PATH` |
| `Wan2.2_VAE.pth` from [`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | Video tokenizer | `WAN_VAE_PATH` |
| [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | Codec text tokenizer | `QWEN_VL_PATH` |
| `model_states.pt` from [`XiaomiRobotics/Xiaomi-Robotics-1-5B`](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-5B) | Policy initialization | `XR1_CKPT_DIR` |
| Processor files from [`XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365`](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365) (below) | Policy training & serving | `PROCESSOR_DIR` |
| `config.json` from [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | Policy VLM config | `XR1_VLM_CONFIG` (optional; defaults to Hub ID) |

## Xiaomi-Robotics-1 processor files

Download only the processor, tokenizer, and config files (weights are not needed):

```bash
hf download XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365 \
    --include "*.json" "*.py" "*.txt" "*.jinja" --local-dir "$PROCESSOR_DIR"
```

## Convert Cosmos3-Nano to DCP

Convert `Cosmos3-Nano` by its registered name so the vision tower is included (use an absolute path
for `$CKPT`):

```bash
CKPT=$PWD/checkpoints
(cd cosmos_framework && python -m cosmos_framework.scripts.convert_model_to_dcp \
    --checkpoint-path Cosmos3-Nano -o "$CKPT/Cosmos3-Nano-dcp-vit")
```

Set `BASE_CHECKPOINT_PATH=$CKPT/Cosmos3-Nano-dcp-vit`.
