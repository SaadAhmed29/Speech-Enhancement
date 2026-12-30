"""Enhance a single audio file with the DTLN model."""

import argparse
from pathlib import Path

import soundfile as sf

from enhancer import DEFAULT_WEIGHTS, SAMPLE_RATE, enhance, load_audio, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="noisy audio file")
    parser.add_argument("output", type=Path, help="where to save the enhanced .wav file")
    parser.add_argument("-m", "--model", type=Path, default=DEFAULT_WEIGHTS,
                        help="model weights (default: %(default)s)")
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"input file not found: {args.input}")

    try:
        samples = load_audio(args.input)
        model = load_model(args.model)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, enhance(model, samples), SAMPLE_RATE)
    print(f"Enhanced file saved at: {args.output}")


if __name__ == "__main__":
    main()
