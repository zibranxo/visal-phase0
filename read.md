# Image Captioning - Usage Guide

## Installation
```bash
# Install dependencies
pip install torch torchvision
pip install pandas numpy matplotlib pillow tqdm pyyaml

# Clone repository
git clone <repo-url>
cd image_captioning
```

## Data Preparation

### Flickr8k Format
Your data directory should be structured as:
```
data/flickr8k/
├── images/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── captions.txt
```

The `captions.txt` file should be CSV format:
```
image,caption
image1.jpg,a dog running in the park
image1.jpg,a brown dog playing outside
image2.jpg,a cat sitting on a chair
...
```

## Training

### Stage 1: Train Decoder (Frozen Encoder)
```bash
python train.py \
    --stage 1 \
    --data-dir ./data/flickr8k \
    --batch-size 32 \
    --epochs 5
```

### Stage 2: Fine-tune Block 6
```bash
python train.py \
    --stage 2 \
    --data-dir ./data/flickr8k \
    --batch-size 48 \
    --epochs 7 \
    --resume ./outputs/flickr8k_stage1/checkpoints/best_checkpoint.pt
```

### Stage 3: Fine-tune Blocks 5-6
```bash
python train.py \
    --stage 3 \
    --data-dir ./data/flickr8k \
    --batch-size 64 \
    --epochs 8 \
    --resume ./outputs/flickr8k_stage2/checkpoints/best_checkpoint.pt
```

## Inference

### Generate Caption for Single Image
```bash
python inference.py \
    --checkpoint ./outputs/flickr8k_stage3/checkpoints/best_checkpoint.pt \
    --vocab ./outputs/flickr8k_stage1/checkpoints/vocabulary.pkl \
    --image ./test_image.jpg
```

### Generate with Attention Visualization
```bash
python inference.py \
    --checkpoint ./outputs/flickr8k_stage3/checkpoints/best_checkpoint.pt \
    --vocab ./outputs/flickr8k_stage1/checkpoints/vocabulary.pkl \
    --image ./test_image.jpg \
    --visualize-attention \
    --output ./attention_viz.png
```

### Batch Process Directory
```bash
python inference.py \
    --checkpoint ./outputs/flickr8k_stage3/checkpoints/best_checkpoint.pt \
    --vocab ./outputs/flickr8k_stage1/checkpoints/vocabulary.pkl \
    --image ./test_images/ \
    --output ./results.csv
```

## Progressive Training: Flickr8k → Flickr30k → MS COCO

### 1. Train on Flickr8k
```bash
# Stages 1-3 as shown above
```

### 2. Transfer to Flickr30k
```bash
python train.py \
    --stage 1 \
    --data-dir ./data/flickr30k \
    --resume ./outputs/flickr8k_stage3/checkpoints/best_checkpoint.pt \
    --epochs 3

python train.py \
    --stage 2 \
    --data-dir ./data/flickr30k \
    --resume ./outputs/flickr30k_stage1/checkpoints/best_checkpoint.pt \
    --epochs 25
```

### 3. Transfer to MS COCO
```bash
python train.py \
    --stage 1 \
    --data-dir ./data/mscoco \
    --resume ./outputs/flickr30k_stage2/checkpoints/best_checkpoint.pt \
    --epochs 5

python train.py \
    --stage 2 \
    --data-dir ./data/mscoco \
    --resume ./outputs/mscoco_stage1/checkpoints/best_checkpoint.pt \
    --epochs 50
```

## Configuration

You can customize training by creating a YAML config file:
```yaml
# custom_config.yaml
experiment_name: "my_experiment"
encoder:
  pretrained: true
  frozen_blocks: [0, 1, 2, 3, 4, 5, 6]
  dropout: 0.4
decoder:
  embed_dim: 512
  hidden_dim: 512
  dropout: 0.4
training:
  num_epochs: 5
  decoder_lr: 0.0005
  batch_size: 32
  grad_clip_max_norm: 5.0
  label_smoothing: 0.1
```

Then use it:
```bash
python train.py --config custom_config.yaml
```

## Monitoring Training

Logs are saved to `./outputs/<experiment_name>/logs/`

Monitor with:
```bash
tail -f ./outputs/flickr8k_stage1/logs/train_*.log
```

## Tips

1. **GPU Memory**: Adjust batch size based on your GPU:
   - 8GB GPU: batch_size=16-32
   - 12GB GPU: batch_size=32-48
   - 16GB+ GPU: batch_size=64+

2. **Gradient Accumulation**: If low on memory:
```python
   # In config
   training:
     batch_size: 16
     gradient_accumulation_steps: 2  # Effective batch size = 32
```

3. **Early Stopping**: Model automatically stops if validation metric doesn't improve

4. **Checkpoints**: Best checkpoint is always saved as `best_checkpoint.pt`