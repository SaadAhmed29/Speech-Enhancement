#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
from DTLN_model import DTLN_model

# Check if running in Google Colab
try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if not IN_COLAB:
    os.environ["CUDA_VISIBLE_DEVICES"]='0'

os.environ['TF_DETERMINISTIC_OPS'] = '1'


# ============================================================================
# DATASET PATHS
# ============================================================================
# Update these paths to match your actual data locations
path_to_train_mix = '/content/voicebank_demand/train/noisy'
# path to folder containing the clean/speech files for training
path_to_train_speech = '/content/voicebank_demand/train/clean'
# path to folder containing the noisy or mixed audio validation data
path_to_val_mix = '/content/voicebank_demand/test/noisy'
# path to folder containing the clean audio validation data
path_to_val_speech = '/content/voicebank_demand/test/clean'

# ============================================================================
# PRETRAINED MODEL PATH
# ============================================================================
# Update this path to point to your DTLN_500h pretrained weights
# Common locations in Colab:
#   - '/content/DTLN_500h.h5' (if uploaded directly)
#   - '/content/drive/MyDrive/DTLN_500h.h5' (if in Google Drive)
pretrained_weights_path = '/content/DTLN/pretrained_model/model.h5'

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================
runName = 'DTLN_model_finetune'
num_layers_to_freeze = 5  # Freeze first 5 layers

# Stop early on a wrong path: otherwise the pretrained weights would be skipped
# and training would silently continue from random initialization.
for path in (path_to_train_mix, path_to_train_speech, path_to_val_mix,
             path_to_val_speech, pretrained_weights_path):
    if not os.path.exists(path):
        sys.exit(f"Path not found: {path}\nUpdate the paths at the top of finetune.py.")

# Keep log symbols from crashing consoles that are not UTF-8 (e.g. Windows)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

# ============================================================================
# BUILD AND CONFIGURE MODEL
# ============================================================================
print("="*60)
print("DTLN MODEL FINE-TUNING")
print("="*60)

# Create model instance
modelTrainer = DTLN_model()

# CRITICAL: Set len_samples to 2 seconds for your short audio files
modelTrainer.len_samples = 2

# Build the model architecture
modelTrainer.build_DTLN_model()

# Load pretrained weights
modelTrainer.load_pretrained_weights(pretrained_weights_path)

# Freeze first 5 layers
modelTrainer.freeze_layers(num_layers_to_freeze=num_layers_to_freeze)

# Compile the model (must be done AFTER freezing layers)
modelTrainer.compile_model()

# ============================================================================
# TRAINING
# ============================================================================
print("\n" + "="*60)
print("TRAINING CONFIGURATION")
print("="*60)
print(f"  Run name: {runName}")
print(f"  Audio chunk length: {modelTrainer.len_samples} seconds")
print(f"  Batch size: {modelTrainer.batchsize}")
print(f"  Max epochs: {modelTrainer.max_epochs}")
print(f"  Learning rate: {modelTrainer.lr}")
print(f"  Frozen layers: {num_layers_to_freeze}")
print("="*60)
print()

# Train the model
modelTrainer.train_model(runName, path_to_train_mix, path_to_train_speech,
                         path_to_val_mix, path_to_val_speech)

print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
print(f"Best model saved at: ./models_{runName}/{runName}.weights.h5")
