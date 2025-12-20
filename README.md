# DTLN Audio Enhancement - Fine-tuning Project

This repository contains scripts for fine-tuning the Dual-signal Transformation LSTM Network (DTLN) model for audio enhancement and noise suppression. The implementation is based on the [original DTLN repository](https://github.com/breizhn/DTLN) and has been adapted for Google Colab with modern TensorFlow/Keras compatibility.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Web Interface](#web-interface)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## 🎯 Overview

DTLN (Dual-signal Transformation LSTM Network) is a real-time audio enhancement model designed for noise suppression. This project provides:
- Fine-tuning capabilities using pretrained DTLN models
- Support for short audio files (2-5 seconds)
- Layer freezing for transfer learning
- Web interface for easy audio enhancement
- Batch audio processing for evaluation
- Model conversion tools for deployment

## ✨ Features

- **Pretrained Model Loading**: Start with DTLN_500h or DTLN_norm_500h weights
- **Transfer Learning**: Freeze early layers to preserve learned features
- **Short Audio Support**: Optimized for 2-5 second audio clips
- **Google Colab Compatible**: Runs seamlessly on Colab's free GPU
- **Streamlit Web Interface**: Upload and enhance audio files through a simple web UI
- **Batch Processing**: Process entire folders of audio files

## 📦 Requirements

```
tensorflow >= 2.10.0
keras >= 3.0.0
numpy
soundfile
librosa
wavinfo
streamlit
```

## 🚀 Installation

### Google Colab

```python
# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Clone repository
!git clone https://github.com/yourusername/dtln-finetuning.git
%cd dtln-finetuning

# Install dependencies
!pip install soundfile librosa wavinfo streamlit
```

### Local Installation

```bash
git clone https://github.com/yourusername/dtln-finetuning.git
cd dtln-finetuning
pip install -r requirements.txt
```

## 📁 Dataset Preparation

### Dataset Structure

```
dataset/
├── noisy_trainset/
│   ├── sample_00001.wav
│   ├── sample_00002.wav
│   └── ...
├── clean_trainset/
│   ├── sample_00001.wav
│   ├── sample_00002.wav
│   └── ...
├── noisy_testset/
│   └── ...
└── clean_testset/
    └── ...
```

### Requirements:
- **File format**: `.wav` files
- **Sample rate**: 16 kHz (automatically resampled if different)
- **Channels**: Mono (stereo files will be converted)
- **Duration**: 2-5 seconds recommended
- **Naming**: Noisy and clean files must have identical names

### Verify Dataset

```python
python verify_dataset.py
```

## 🎓 Training

### Training from Scratch

```bash
python run_training.py
```

### Fine-tuning with Pretrained Weights

1. **Download pretrained model**:
   - `DTLN_500h.h5` (without normalization)
   - `DTLN_norm_500h.h5` (with normalization)
   
   Available from: [DTLN Repository](https://github.com/breizhn/DTLN)

2. **Update `run_training.py`**:
   - Set dataset paths
   - Set pretrained model path (`.h5` file)
   - Configure number of layers to freeze

3. **Start training**:

```bash
python run_training.py
```

### Training Output

```
Training samples: 11692
Validation samples: 604
Steps per epoch (train): 365
Steps per epoch (val): 18

Epoch 1/20
365/365 ━━━━━━━━━━━━━━━━━━━━ 42s - loss: -7.9071 - val_loss: -17.1567
```

Training will:
- Save best weights automatically
- Reduce learning rate when validation plateaus
- Stop early if no improvement

**Output**:
```
models_DTLN_model_finetune/
├── DTLN_model_finetune.weights.h5
└── training_DTLN_model_finetune.log
```

## 🧪 Evaluation

### Batch Processing

Process entire folders of audio files:

```bash
python run_evaluation.py \
    -i /path/to/noisy/folder \
    -o /path/to/output/folder \
    -m ./models_DTLN_model_finetune/DTLN_model_finetune.weights.h5
```

Features:
- Processes all `.wav` files recursively
- Preserves folder structure
- Handles resampling and stereo-to-mono conversion automatically

## 🌐 Web Interface

### Launch Streamlit App

```bash
streamlit run app.py
```

### Using the Web Interface

1. Open the app in your browser (typically `http://localhost:8501`)
2. Upload a noisy audio file (`.wav` format)
3. Click "Enhance Audio"
4. Download the enhanced audio file

The web interface:
- Accepts `.wav` files
- Shows audio waveforms before and after enhancement
- Allows playback of original and enhanced audio
- Provides instant download of enhanced files

## 🐛 Troubleshooting

### Training Issues

**"Training samples: 0"**
- Audio files are too short
- Solution: Set `modelTrainer.len_samples = 2` in `run_training.py`

**"Layer count mismatch"**
- Model type doesn't match pretrained weights
- Solution: Use `norm_stft=True` for `DTLN_norm_500h.h5`, `False` for `DTLN_500h.h5`

**"Out of memory"**
- Batch size too large
- Solution: Reduce `modelTrainer.batchsize = 16`

### Web Interface Issues

**Port already in use**
- Solution: Use a different port: `streamlit run app.py --server.port 8502`

**Audio upload fails**
- Ensure file is `.wav` format
- Check file size (< 10MB recommended)

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

**Based on the original DTLN implementation by Nils L. Westhausen**
- Repository: https://github.com/breizhn/DTLN
