"""Compare noisy and enhanced speech against clean references (PESQ, STOI, SI-SNR)."""

import argparse
from pathlib import Path

import numpy as np
from pesq import PesqError, pesq
from pystoi import stoi
from tqdm import tqdm

from enhancer import SAMPLE_RATE, AudioError, load_audio


def si_snr(reference, estimation, eps=1e-8):
    """Scale-Invariant Signal-to-Noise Ratio (SI-SNR) in dB."""
    reference = reference - np.mean(reference)
    estimation = estimation - np.mean(estimation)

    proj = np.sum(estimation * reference) * reference / (np.sum(reference**2) + eps)
    noise = estimation - proj

    ratio = np.sum(proj**2) / (np.sum(noise**2) + eps)
    return 10 * np.log10(ratio + eps)


def score(clean, signal):
    return (pesq(SAMPLE_RATE, clean, signal, "wb"),
            stoi(clean, signal, SAMPLE_RATE, extended=False),
            si_snr(clean, signal))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, required=True, help="folder with clean .wav files")
    parser.add_argument("--noisy", type=Path, required=True, help="folder with noisy .wav files")
    parser.add_argument("--enhanced", type=Path, required=True, help="folder with enhanced .wav files")
    args = parser.parse_args()

    for folder in (args.clean, args.noisy, args.enhanced):
        if not folder.is_dir():
            parser.error(f"folder not found: {folder}")

    files = sorted(p for p in args.clean.rglob("*") if p.suffix.lower() == ".wav")
    noisy_scores, enhanced_scores, skipped = [], [], []

    for path in tqdm(files):
        name = path.relative_to(args.clean)
        try:
            # Everything is compared at 16 kHz mono, the format the model outputs.
            signals = [load_audio(folder / name).astype(np.float64)
                       for folder in (args.clean, args.noisy, args.enhanced)]
            length = min(len(signal) for signal in signals)
            clean, noisy, enhanced = (signal[:length] for signal in signals)
            scores = score(clean, noisy), score(clean, enhanced)
        except (AudioError, PesqError) as error:
            skipped.append(f"{name}: {error}")
            continue
        noisy_scores.append(scores[0])
        enhanced_scores.append(scores[1])

    for message in skipped:
        print(f"Skipped {message}")
    if not noisy_scores:
        parser.exit(1, "Error: no files could be evaluated.\n")

    noisy_mean = np.mean(noisy_scores, axis=0)
    enhanced_mean = np.mean(enhanced_scores, axis=0)
    print(f"\nResults over {len(noisy_scores)} files ({len(skipped)} skipped)\n")
    print(f"PESQ   | Noisy: {noisy_mean[0]:.3f} -> Enhanced: {enhanced_mean[0]:.3f}")
    print(f"STOI   | Noisy: {noisy_mean[1]:.3f} -> Enhanced: {enhanced_mean[1]:.3f}")
    print(f"SI-SNR | Noisy: {noisy_mean[2]:.2f} dB -> Enhanced: {enhanced_mean[2]:.2f} dB")


if __name__ == "__main__":
    main()
