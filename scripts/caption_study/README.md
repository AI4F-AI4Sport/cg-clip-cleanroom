# MARS caption study

The scripts behind [mars-captions-haiku-5-5](https://github.com/AI4F-AI4Sport/mars-captions-haiku-5-5): they made
and cleaned the Claude Haiku 5.5 captions of the MARS train split and compared them with the Phi-4-multimodal
captions of this repository (`STUDY.md` there has the method and the results).

| script | what it does |
|---|---|
| `haiku_caption_runner.py` | captions every MARS train frame through the Claude Code CLI (resumable, usage-limit aware) |
| `clean_haiku_captions.py` | raw runner output -> the released captions (last attempt per image; "girl" -> "woman" in the 40 refused tracklets) |
| `build_hf_release.py` | released captions -> `captions.parquet` and the Hugging Face card, with every count checked |
| `judge_captions.py` | the blinded accuracy panel: make items, ask the judge CLIs, score |
| `identity_retrieval.py` | zero-shot caption -> image identity retrieval with frozen CLIP ViT-B/16 |
| `build_text_memories.sh` | the CG-CLIP text memories of each caption set |

```bash
# captions (any machine with the Claude Code CLI), then clean and package
python scripts/caption_study/haiku_caption_runner.py --root $MARS --out out --workers 24
python scripts/caption_study/clean_haiku_captions.py out/captions.jsonl haiku-ped-v2_all.jsonl
python scripts/caption_study/build_hf_release.py haiku-ped-v2_all.jsonl README.md hf/

# text memories and zero-shot retrieval (GPU)
bash scripts/caption_study/build_text_memories.sh
python scripts/caption_study/identity_retrieval.py --index $CGCLIP_DATA/MARS/cgclip_index.json \
  --images-from pedestrian-v1_k4.jsonl --set phi4_k4=pedestrian-v1_k4.jsonl \
  --set phi4_k4_para=pedestrian-v1_k4.jsonl+pedestrian-v1_k4_para2.jsonl \
  --set haiku_k4=haiku-ped-v2_k4.jsonl --set haiku_all=haiku-ped-v2_all.jsonl --out identity_retrieval.json

# training: CG-CLIP with each text memory (seeds 1234-1236; the Phi-4 runs are plain configs/mars.yaml)
H="memory.text_memory_dir=\$CGCLIP_DATA/MARS/text_memory_haiku"
python scripts/train.py --config configs/mars.yaml --set memory.text_memory=haiku_all_caption_idtext "$H" \
  run.seed=1234 --name mars_m4_haiku_s1234
python scripts/train.py --config configs/mars.yaml --config configs/ablations/text_idtext.yaml --name mars_m4_idtext_s1234
python scripts/train.py --config configs/mars.yaml --config configs/ablations/mem_text.yaml \
  --set memory.text_memory=haiku_all_caption "$H" --name mars_textonly_haiku_all_s1234   # also phi4_k4, haiku_k4
python scripts/train.py --config configs/mars.yaml --config configs/ablations/mem_text.yaml \
  --config configs/ablations/text_idtext.yaml --name mars_textonly_idtext_s1234

# judges: DIR holds items.jsonl (from `make`, or results/judge/items.jsonl of the captions repository) and the
# judged MARS frames in DIR/img/<path relative to the MARS root>
python scripts/caption_study/judge_captions.py judge DIR gpt      # also gemini, claude
python scripts/caption_study/judge_captions.py score DIR
```
