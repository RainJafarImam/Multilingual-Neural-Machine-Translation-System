# Multilingual Neural Machine Translation System

A Transformer-based neural machine translation (NMT) system fine-tuned to translate across **7 languages**: English, Hindi, Kannada, Spanish, French, German, and Japanese — built as a Skill Based Project (SBP) for MSc Data Science at Dayananda Sagar University.

**Author:** Jafar (Rain Jafar Imam) — SCA25MSD059
**Programme:** MSc Data Science, School of Computer Applications, Dayananda Sagar University

## Overview
This project fine-tunes Meta's **NLLB-200-distilled-600M** model on parallel corpora (OPUS-100 and AI4Bharat Samanantar) to build a practical, multi-directional translation system. Rather than treating each language pair independently, the model is fine-tuned across **12 directed translation pairs** (6 language pairs × both directions), all centered on English:

`en↔hi, en↔kn, en↔es, en↔fr, en↔de, en↔ja`

It also demonstrates **zero-shot translation** between non-English pairs (e.g. Hindi↔Kannada) that the model was never directly fine-tuned on, showcasing NLLB-200's multilingual transfer capability.

## Key Features
- **Automatic language detection** — identifies the source language automatically so users don't need to specify it
- **Context-aware, paragraph-level translation** — translates full paragraphs as a unit (rather than sentence-by-sentence) to preserve cross-sentence context like pronoun references and tense agreement
- **Multi-metric evaluation** — BLEU (SacreBLEU), chrF, and ROUGE scores computed on the **FLORES-200** benchmark (1012 professionally-translated, index-aligned parallel sentences across 200 languages)
- **Interactive web UIs** — both a Gradio app and a Streamlit app (tunneled via Cloudflare) for live translation demos
- **Resume-safe training** — automatically detects and loads a previously fine-tuned model checkpoint to avoid retraining from scratch after a kernel restart

## Real Engineering Problems Solved
- **CUDA out-of-memory (OOM) errors** on Kaggle/Colab T4 GPUs — resolved via `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, gradient checkpointing, and dynamic batch padding
- **FLORES-200 dataset authentication** — the original `facebook/flores` dataset stopped working after Hugging Face disabled script-based datasets; migrated to the gated, script-free `openlanguagedata/flores_plus` replacement with token-based authentication
- **Garbled/repetitive translation output** — traced to the model being left in training mode with the KV cache disabled (for gradient checkpointing); fixed by calling `model.eval()` and re-enabling `use_cache` before inference
- **Pip dependency conflicts on Kaggle** — resolved version mismatches between `transformers`, `accelerate`, and `datasets` (Kaggle's preinstalled versions were too old to support `gradient_checkpointing`, `optim="adafactor"`, and `processing_class=tokenizer`)

## Methodology
1. **Data preparation** — ≥1000 parallel sentence pairs loaded per direction from OPUS-100 / Samanantar
2. **Preprocessing & tokenization** — NLLB-style source/target language tagging, tokenized separately per directed pair due to the tokenizer's stateful `src_lang`/`tgt_lang`
3. **Fine-tuning** — `Seq2SeqTrainer` with dynamic padding (`DataCollatorForSeq2Seq`) across all 12 directed pairs
4. **Automatic language detection** — wraps `langdetect`, mapped to the 7 supported languages
5. **Context-aware translation** — paragraph-level translation using sentence splitting + unified context
6. **Evaluation** — FLORES-200 devtest split, batched translation, BLEU/chrF/ROUGE scoring across all fine-tuned pairs plus zero-shot Hindi↔Kannada
7. **Visualization** — bar charts comparing BLEU/chrF across all evaluated language pairs
8. **Deployment demos** — Gradio app (in-notebook) and a standalone Streamlit app served via Cloudflare tunnel

## Results
- Fine-tuned pairs (all involving English) generally outperform the zero-shot Hindi↔Kannada pair, demonstrating the direct benefit of fine-tuning
- Even the zero-shot pair produces reasonable translations, showing NLLB-200's strong multilingual transfer from its 200-language pretraining

## Project Structure
```
Multilingual-Neural-Machine-Translation-System/
├── README.md
└── notebooks/
    └── Multilingual-Neural-Machine-Translation-System.ipynb   # Full end-to-end pipeline
```

## How to Run
1. Open the notebook on **Kaggle** (recommended) or Google Colab
2. **Settings → Accelerator → GPU T4 x2** (or P100)
3. **Settings → Internet → On** (required for pip installs and dataset/model downloads)
4. **Add-ons → Secrets → Add secret**: name it `HF_TOKEN`, value = your Hugging Face access token (needed for FLORES-Plus dataset access)
5. Run all cells — training will auto-skip if a previously fine-tuned model checkpoint is found

## Tech Stack
Python, PyTorch, Hugging Face `transformers` & `datasets`, NLLB-200-distilled-600M, OPUS-100, AI4Bharat Samanantar, FLORES-200 (FLORES-Plus), SacreBLEU, ROUGE, Gradio, Streamlit, Kaggle T4 GPU

## Languages Supported
🇬🇧 English · 🇮🇳 Hindi · 🇮🇳 Kannada · 🇪🇸 Spanish · 🇫🇷 French · 🇩🇪 German · 🇯🇵 Japanese
