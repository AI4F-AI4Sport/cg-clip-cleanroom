"""Build an identity text memory file. Training venv.

    python scripts/build_text_memory.py --index IDX.json --captions captions.jsonl [--paraphrases para.jsonl] \
        --mode {caption,caption_idtext,idtext} --out DIR/<mode>.pt [--clip-weights ViT-B-16.pt] [--device cuda]
"""

import sys

from cgclip.captions.text_memory import main

if __name__ == "__main__":
    sys.exit(main())
