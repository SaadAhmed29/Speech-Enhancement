# DTLN Noise Suppression

Remove background noise from speech recordings with a fine-tuned Dual-signal Transformation LSTM Network (DTLN). The repository contains a web app, command-line tools for single files and folders, and the scripts used for fine-tuning and evaluation.

The model is based on the [original DTLN implementation](https://github.com/breizhn/DTLN) by Nils L. Westhausen, adapted to TensorFlow with Keras 3.

## Quick start

The app was last tested with Python 3.11 and TensorFlow 2.21.

```bash
git clone https://github.com/SaadAhmed29/Speech-Enhancement.git
cd Speech-Enhancement
python -m venv venv
```

Activate the environment with `venv\Scripts\activate` on Windows or `source venv/bin/activate` on Linux and macOS, then run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`, upload a WAV file of up to 100 MB and select **Enhance audio**. You can then compare the waveforms, play both versions and download the result.

The fine-tuned weights are included, so nothing else needs to be downloaded. Input of any sample rate or channel count is accepted. Output is always 16 kHz mono.

## Command line

Enhance one file:

```bash
python convert.py noisy.wav enhanced.wav
```

Enhance every WAV file in a folder, including subfolders:

```bash
python evaluation_prep.py -i path/to/noisy -o path/to/enhanced
```

Both commands use `DTLN_model_finetune2.weights.h5` by default. Pass `-m path/to/weights.h5` to use other weights.

## Evaluation

`eval.py` compares noisy and enhanced speech against clean references using PESQ, STOI and SI-SNR. It needs a few extra packages, and `pesq` requires a C/C++ compiler to install (on Windows, the Microsoft C++ Build Tools).

```bash
pip install -r requirements-eval.txt
python eval.py --clean path/to/clean --noisy path/to/noisy --enhanced path/to/enhanced
```

Files are matched by name, so the three folders must use the same file names. Files that cannot be scored are listed and left out of the averages.

## Fine-tuning

Training uses pairs of noisy and clean recordings with identical file names:

```
dataset/
├── train/
│   ├── noisy/
│   └── clean/
└── test/
    ├── noisy/
    └── clean/
```

Training files must be 16 kHz mono WAV and at least 2 seconds long. They are not resampled, and shorter files are ignored.

1. Edit the dataset paths and `pretrained_weights_path` at the top of `finetune.py`. The included `pretrained_model/model.h5` is a suitable starting point.
2. Run `python finetune.py`.

The script freezes the first five layers and trains for up to 20 epochs, stopping early when the validation loss no longer improves. The best weights and a training log are saved in `models_DTLN_model_finetune/`.

TensorFlow has no GPU support on native Windows from version 2.11, so use WSL2, Linux or Google Colab for GPU training.

## Project structure

| Path | Purpose |
|---|---|
| `app.py` | Streamlit web app |
| `enhancer.py` | Audio loading and enhancement shared by the app and scripts |
| `convert.py` | Enhance a single file |
| `evaluation_prep.py` | Enhance a folder of files |
| `eval.py` | Compute PESQ, STOI and SI-SNR |
| `finetune.py` | Fine-tune from pretrained weights |
| `DTLN_model.py` | Model definition, data generator and training loop |
| `DTLN_model_finetune2.weights.h5` | Fine-tuned weights used by default |
| `pretrained_model/` | Original pretrained models (Keras, TFLite and ONNX) |

## Troubleshooting

**The port is already in use.** Choose another one: `streamlit run app.py --server.port 8502`.

**Training reports 0 samples.** The recordings are shorter than the training chunk. Lower `modelTrainer.len_samples` in `finetune.py`.

**Training runs out of memory.** Set a smaller batch size in `finetune.py`, for example `modelTrainer.batchsize = 16`.

**The `DTLN_norm_*.h5` weights fail with a `KerasTensor` error.** The normalized model variant does not build under Keras 3. Use `model.h5` or the fine-tuned weights.

## License

Released under the MIT License. See [LICENSE](LICENSE).
