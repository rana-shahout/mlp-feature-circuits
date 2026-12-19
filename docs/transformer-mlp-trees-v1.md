# Phase 6 · Next-token exits at the MLP input

## Model selection before download

Use public English decoder-only base checkpoints with a common reported zero-shot HellaSwag evaluation. Prioritize the smallest class (under 200M parameters), require 40% and choose the highest score in that class. This operational definition of competitiveness covers the compared models only. During planning a tentative 12-point distance rule would have selected the larger model. We chose the class criterion after inspecting published benchmarks, before collecting experimental outcomes, to reflect the size preference. Independent review accepted this rule.

| HF base and benchmark source | Parameters | Layers | Hidden | MLP | Vocabulary | HellaSwag |
|---|---:|---:|---:|---:|---:|---:|
| [SmolLM-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | 134,515,008 | 30 | 576 | 1,536 | 49,152 | 41.2 |
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | 134,515,008 | 30 | 576 | 1,536 | 49,152 | 42.1 |
| [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) | 361,821,120 | 32 | 960 | 2,560 | 49,152 | 54.5 |

All use Llama-style pre-normalized causal blocks, grouped-query attention and SwiGLU. The selected SmolLM2-135M gives up 12.4 points against the larger model. Storing 26,624 positions at every layer in float32 takes 1.71 GiB versus 3.05 GiB. A direct vocabulary matrix needs 28.31M versus 47.19M weights. At 8192 tokens and 16 epochs one dense forward plus both backward products costs up to 11.13 versus 18.55 trillion MACs per classifier. Pilot actual throughput before scaling.

Pin HuggingFaceTB/SmolLM2-135M weights, config and tokenizer to 93efa2f097d58c2a74874c7e644dbc9b0cee75a2. Keep it frozen. Use the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) V2 GPT4 train text at f54c09fd23315a6f9c86f9dc80f725de7d8f9c64. Restrict reading to a prefix of training documents. Short simple English and possible pretraining overlap limit generalization. No held-out test access.

## Design

Use one window per document, 33 ordinary token IDs, no padding, input positions 0–31 and actual labels 1–32. Freeze unique document and window identities and shuffled partition assignments before fitting. TRAIN 8192 tokens and SELECT 2048 for dictionaries, FIT 8192 and TUNE 2048 for readouts, SCREEN 2048 for development, VAL 4096 for final assessment. All comparisons use identical positions. Record unigram and full prediction on those positions. Never use transformer predictions as training signals.

Hook every normalized MLP input, check causality and terminate prefix inference before that MLP. Include the tied output projection as a heuristic diagnostic. Compare dense and calibrated sparse SAE, supervised TC, shared JOINT, frozen random and RAW with affine, native where available, CART and one hidden layer. Include jointly trained equivalents and budget-matched direct probes with access to TRAIN and FIT. Keep all vocabulary classes.

Primary threshold is full validation accuracy less one percentage point. Also assess two and five points. Require four of five paired seeds at one common setting. Linear failure requires all applicable optimized affine routes to fail. Report unresolved convergence separately. Use paired seed differences and document bootstrap. Do not select a layer on VAL. Report empirical coverage ceilings after locking trees. Count all prefix, feature, gate, readout and token-selection costs separately. Timings on cached activations cannot establish autoregressive speedups. Stop after validation and publication.
