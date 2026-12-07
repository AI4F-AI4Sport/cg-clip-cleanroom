"""Data package. Importing it registers the index builders "mars", "ilidsvid", "synthetic" in DATASET_BUILDERS.

The caption venv imports cgclip.data.sampling, which runs this file: keep this file and the modules it imports free
of torchvision / cgclip.clip / cgclip.model imports."""

from cgclip.data import ilidsvid, mars, synthetic  # noqa: F401
