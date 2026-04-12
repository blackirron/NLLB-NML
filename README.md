# NLLB En→Hi — Fine-tuned Translation Models

> Live demo: [beck-flame.vercel.app](https://beck-flame.vercel.app)  
> Frontend repo: [github.com/Mayank2305Mishra/NML-Frontend](https://github.com/Mayank2305Mishra/NML-Frontend)

---

## What is this?

Two fine-tuned English → Hindi translation models built on top of Meta's **NLLB-200-distilled-600M**, each specialised for a different register of language.

| Model | HF Space | Best for |
|-------|----------|----------|
| **Mixed v1** | `Mayank2305/nllb-en-hi-formal` | Documents, news, professional content |
| **Mixed v2** | `Mayank2305/nllb-en-hi-casual` | Podcasts, YouTube, conversational Hinglish |

---

## Fine-tuning approach — LoRA / PEFT

Both models were fine-tuned using **LoRA (Low-Rank Adaptation)** via the HuggingFace `peft` library. LoRA freezes the original model weights and injects small trainable rank-decomposition matrices into the attention layers, which means:

- Training is fast and memory-efficient (~1.2 GB per adapter vs ~2.4 GB full fine-tune)
- The base NLLB-600M weights are untouched and reusable
- Each adapter is independently swappable at inference time

```
Base model: facebook/nllb-200-distilled-600M
Method:     PEFT / LoRA
Device:     CPU (HF free tier)
Beam size:  2 (optimised for speed)
Max length: 80 tokens
```

### Training data

| Dataset | Used in |
|---------|---------|
| Formal Hindi parallel corpus | v1 (formal) |
| YouTube / podcast Hinglish | v2 (casual) |
| OPUS News | v1 + v2 (mixed) |

---

## Benchmark scores

Evaluated on **FLORES-200** and **WMT** benchmarks. SOTA numbers are from original model papers (base, non-fine-tuned).

### Formal domain

| Model | BLEU ↑ | chrF ↑ | TER ↓ |
|-------|--------|--------|-------|
| **Mixed v1** (ours) | **24.11** | **47.05** | **65.11** |
| **Mixed v2** (ours) | 21.69 | 46.53 | 67.53 |
| NLLB-3.3B (base) | 25.5 | 50.0 | 64.0 |
| MADLAD-400 (base) | 24.0 | 49.0 | 65.0 |
| NLLB-600M (base) | 18.59 | 43.28 | 72.11 |
| M2M-100 (base) | 21.5 | — | — |
| IndicTrans2 (base) | 21.0 | — | — |

### Podcast / casual domain

| Model | BLEU ↑ |
|-------|--------|
| **Mixed v2** (ours) | **32.85** |
| NLLB-3.3B (base) | 34.0 |
| MADLAD-400 (base) | 32.5 |
| NLLB-600M (base) | 28.69 |
| M2M-100 (base) | 29.0 |

### Key takeaways

- **Mixed v1** improves BLEU by +5.52 and chrF by +3.77 over the untuned 600M base on the formal domain
- **Mixed v2** beats MADLAD-400 (a much larger base model) on podcast/casual content
- Both models outperform the base 600M across every evaluated domain despite being the same parameter count

---

## API

Two separate HF Spaces, one model each for faster cold starts and lower RAM usage.

```
POST https://mayank2305-nllb-formal.hf.space/translate
POST https://mayank2305-nllb-casual.hf.space/translate

Body:     { "text": "...", "max_length": 80, "num_beams": 2 }
Response: { "translated": "...", "source": "...", "model": "..." }

Batch (plain array, max 10):
POST /translate/batch  →  ["text1", "text2", ...]
```

---

## Metrics explained

- **BLEU** — n-gram overlap between prediction and reference. Higher is better.
- **chrF** — character n-gram F-score. More robust for morphologically rich languages like Hindi. Higher is better.
- **TER** — Translation Edit Rate. Number of edits needed to match reference. Lower is better.

---

*Base model: [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) · Fine-tuning: PEFT/LoRA · Evaluation: FLORES-200, WMT*
