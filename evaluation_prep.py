"""Enhance every .wav file in a folder, keeping the folder structure."""

import argparse
from pathlib import Path

import soundfile as sf

from enhancer import (DEFAULT_WEIGHTS, SAMPLE_RATE, AudioError, enhance,
                      load_audio, load_model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", type=Path, required=True,
                        help="folder with noisy .wav files")
    parser.add_argument("-o", "--output", type=Path, required=True,
                        help="folder for the enhanced files")
    parser.add_argument("-m", "--model", type=Path, default=DEFAULT_WEIGHTS,
                        help="model weights (default: %(default)s)")
    args = parser.parse_args()

    if not args.input.is_dir():
        parser.error(f"input folder not found: {args.input}")
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output folders must differ, or the noisy files are overwritten")

    files = sorted(p for p in args.input.rglob("*") if p.suffix.lower() == ".wav")
    if not files:
        parser.error(f"no .wav files found in {args.input}")

    try:
        model = load_model(args.model)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")

    failed = 0
    for number, path in enumerate(files, start=1):
        name = path.relative_to(args.input)
        try:
            samples = load_audio(path)
        except AudioError as error:
            failed += 1
            print(f"[{number}/{len(files)}] skipped {name}: {error}")
            continue
        target = args.output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(target, enhance(model, samples), SAMPLE_RATE)
        print(f"[{number}/{len(files)}] enhanced {name}")

    print(f"\nDone: {len(files) - failed} enhanced, {failed} skipped.")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
