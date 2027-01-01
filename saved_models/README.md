# Saved Model Checkpoints

Large `.pt` checkpoint files are excluded from Git tracking via `.gitignore` and stored locally under `models/` (or copied here).

## Trained Checkpoints (Held-Out Test Set, `n = 2,661`)

| File | Architecture | Params | Best Epoch | Test Acc | Top-3 Acc | Macro F1 |
|---|---|---:|---:|---:|---:|---:|
| `models/cnn_best.pt` | Basic CNN (from scratch) | 423,082 | 10 / 12 | 55.17% | 85.12% | 51.40% |
| `models/resnet18_best.pt` | ResNet18 (transfer learning) | 11,181,642 | 8 / 8 | **82.71%** | **97.52%** | **81.47%** |

## Reproduce Training

```bash
python -m src.train --model both --epochs-cnn 12 --epochs-resnet 8 --warmup-resnet 2 --batch-size 64
python -m src.evaluate --model both --batch-size 64
```
