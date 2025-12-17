import numpy as np
from pesq import pesq
from pystoi import stoi
import os
import soundfile as sf
from tqdm import tqdm

def si_snr(reference, estimation, eps=1e-8):
    """
    Scale-Invariant Signal-to-Noise Ratio (SI-SNR)
    """
    reference = reference - np.mean(reference)
    estimation = estimation - np.mean(estimation)

    proj = np.sum(estimation * reference) * reference / (np.sum(reference**2) + eps)
    noise = estimation - proj

    ratio = np.sum(proj**2) / (np.sum(noise**2) + eps)
    return 10 * np.log10(ratio + eps)



# ==============================
# PATHS (EDIT IF NEEDED)
# ==============================
CLEAN_DIR = "/content/voicebank_demand/test/clean"
NOISY_DIR = "/content/voicebank_demand/test/noisy"
ENH_DIR   = "/content/enhanced"

FS = 16000

# ==============================
# METRIC STORAGE
# ==============================
pesq_noisy_scores = []
pesq_enh_scores = []

stoi_noisy_scores = []
stoi_enh_scores = []

sisnr_noisy_scores = []
sisnr_enh_scores = []

# ==============================
# ITERATE OVER FILES
# ==============================
file_list = sorted(os.listdir(CLEAN_DIR))

for file in tqdm(file_list):
    if not file.endswith(".wav"):
        continue

    # Load audio
    clean, fs = sf.read(os.path.join(CLEAN_DIR, file))
    noisy, _ = sf.read(os.path.join(NOISY_DIR, file))
    enh, _   = sf.read(os.path.join(ENH_DIR, file))

    # Ensure same length
    min_len = min(len(clean), len(noisy), len(enh))
    clean = clean[:min_len]
    noisy = noisy[:min_len]
    enh   = enh[:min_len]

    # ==============================
    # METRICS
    # ==============================
    # PESQ
    pesq_noisy_scores.append(pesq(FS, clean, noisy, 'wb'))
    pesq_enh_scores.append(pesq(FS, clean, enh, 'wb'))

    # STOI
    stoi_noisy_scores.append(stoi(clean, noisy, FS, extended=False))
    stoi_enh_scores.append(stoi(clean, enh, FS, extended=False))

    # SI-SNR
    sisnr_noisy_scores.append(si_snr(clean, noisy))
    sisnr_enh_scores.append(si_snr(clean, enh))

# ==============================
# AVERAGE RESULTS
# ==============================
print("\n====== VOICEBANK-DEMAND EVALUATION ======\n")

print(f"PESQ   | Noisy: {np.mean(pesq_noisy_scores):.3f} → Enhanced: {np.mean(pesq_enh_scores):.3f}")
print(f"STOI   | Noisy: {np.mean(stoi_noisy_scores):.3f} → Enhanced: {np.mean(stoi_enh_scores):.3f}")
print(f"SI-SNR | Noisy: {np.mean(sisnr_noisy_scores):.2f} dB → Enhanced: {np.mean(sisnr_enh_scores):.2f} dB")
