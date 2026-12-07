"""Export a training checkpoint as an inference model folder (config.json + model.safetensors).

    python scripts/export_inference.py --ckpt RUN/last.pt --out RUN/inference

`final_metrics.json` must sit next to the training checkpoint. Load the result with
`CGCLIPInference.from_pretrained("RUN/inference")`.
"""

from __future__ import annotations

import argparse

from cgclip.export.inference import export_inference_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="training checkpoint (last.pt)")
    ap.add_argument("--out", required=True, help="output folder")
    args = ap.parse_args()
    config = export_inference_model(args.ckpt, args.out)
    print(f"exported to {args.out}: feat {config['feat']}, dim {config['dim']}, {config['num_cams']} cameras")


if __name__ == "__main__":
    main()
