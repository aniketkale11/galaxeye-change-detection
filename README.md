# Binary Change Detection on EO-SAR Image Pairs
**GalaxEye Space — AI Research Intern Assignment**

## Description
This project implements binary change detection on paired 
Electro-Optical (EO) and Synthetic Aperture Radar (SAR) 
satellite imagery. Given pre-event and post-event image pairs, 
the model predicts a binary pixel-level change mask:
- 1 = Change (damaged/destroyed buildings)
- 0 = No Change (intact/background)

---

## Requirements
- Python 3.10+

Install all dependencies:
```bash
pip install -r requirements.txt
```

---

## Environment Setup
```bash
# Create virtual environment
python -m venv galaxeye_env

# Activate (Windows)
galaxeye_env\Scripts\activate

# Activate (Linux/Mac)
source galaxeye_env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Dataset Structure
Download dataset from HuggingFace:
https://huggingface.co/datasets/doron333/change-detection-dataset

After downloading, place data as follows:

data/
├── train/
│   ├── pre-event/    ← EO images before disaster
│   ├── post-event/   ← SAR images after disaster
│   └── target/       ← annotation masks (0,1,2,3)
├── val/
│   ├── pre-event/
│   ├── post-event/
│   └── target/
└── test/
├── pre-event/
├── post-event/
└── target/


Label Remapping (applied automatically in code):
- 0 (Background) → 0 No Change
- 1 (Intact)     → 0 No Change
- 2 (Damaged)    → 1 Change
- 3 (Destroyed)  → 1 Change

---

## Training
Open `Galexy.ipynb` in Google Colab:

1. Go to Runtime → Change runtime type → T4 GPU
2. Run Cell 1 (Imports)
3. Run Cell 2 (Download dataset)
4. Run Cell 3-5 (Extract and verify data)
5. Run Cell 6 (Data exploration)
6. Run Cell 7-8 (Dataset class and DataLoaders)
7. Run Cell 9 (Model)
8. Run Cell 10 (Loss and metrics)
9. Run Cell 11 (Training) ← runs from scratch

Training configuration (config.yaml):
- Model: U-Net ResNet34
- Epochs: 30 (early stopping patience=5)
- Batch size: 8
- Learning rate: 0.0001
- Image size: 256x256
- Loss: Dice + BCE (pos_weight=5.0)

---

## Evaluation
After training, run evaluation cells in notebook:

```python
# Load best model
model.load_state_dict(torch.load('best_model.pth'))
model.eval()

# Run Cell 12 → Validation metrics
# Run Cell 13 → Test metrics
# Run Cell 14 → Confusion matrix
# Run Cell 15 → Visualizations
```

---

## Model Weights
Download trained model checkpoint:

[best_model.pth — Google Drive](https://drive.google.com/file/d/1jN_33IbNj95AB4RjnRkg4zF_H4m8y1f-/view?usp=sharing)

---

## Results

### Validation Set
| Metric    | Score  |
|-----------|--------|
| Precision | 0.2365 |
| Recall    | 0.2323 |
| F1 Score  | 0.2055 |
| IoU       | 0.1414 |

### Test Set
| Metric    | Score  |
|-----------|--------|
| Precision | 0.0123 |
| Recall    | 0.0022 |
| F1 Score  | 0.0036 |
| IoU       | 0.0018 |

> Note: Test set contains almost no change pixels (0.01%)
> making test metrics very low. Validation metrics better
> represent true model performance.

---

## Citation / References
- Ronneberger et al. U-Net (2015) https://arxiv.org/abs/1505.04597
- Daudt et al. FC-EF (2018) https://arxiv.org/abs/1810.08462
- Chen et al. BIT (2021) https://arxiv.org/abs/2103.00208
- Bandara & Patel ChangeFormer (2022) https://arxiv.org/abs/2201.01293
- segmentation-models-pytorch https://github.com/qubvel/segmentation_models.pytorch
