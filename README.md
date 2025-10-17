# EEG-CNN-Souping: Interpretable Emotion Recognition from EEG Signals

This repository implements the **EEG-CNN-Souping** framework described in  
📄 *EEG-CNN-Souping: Interpretable emotion recognition from EEG signals using model soups and Grad-CAM*  
(2025, Computers & Electrical Engineering, Elsevier).

## 🧠 Overview
EEG-CNN-Souping trains the same CNN on multiple image resolutions and averages their weights (Uniform Model Soup) for improved generalization and interpretability using Grad-CAM.

### 🧩 Architecture Summary
- 6 Conv Blocks + AdaptiveAvgPool
- Dropout 0.5, Adam Optimizer
- LR = 1e-4, Weight Decay = 1e-4
- Epochs = 15, Batch Size = 6
- Image Sizes: 112–448
- Grad-CAM for interpretability

## ⚙️ Setup

```bash
pip install -r requirements.txt
```
Edit `.env` to set your dataset paths.

## 🚀 Run Training
```bash
python eeg_cnn_soup.py
```
Outputs checkpoints, uniform soup, metrics, and Grad-CAM visualizations.

## 📊 Output
- `checkpoints_soup/`
- Final test metrics and Grad-CAM overlays

## ✨ Author
**Sheeraz Ahmad Khan**  
AI Engineer & Researcher — EEG-based Emotion Recognition
