# Phase 1 · Gemma 4 E4B weight comparison

## Question

Where do the two successive changes to Gemma 4 E4B concentrate, and which parts of the decoder are worth testing for selective transfer? This is a training-free comparison of stored checkpoints. It makes no inference about the effect of a weight edit on task performance.

## Checkpoints and scope

Use the BF16 files in [the checkpoint lock](../checkpoints.json). A denotes Google's pretrained E4B, B Google's instruction-tuned E4B-IT, and C NVIDIA's Nemotron 3.5 Bolt E4B. NVIDIA identifies B as its parent. A and B are corresponding releases. A difference between releases need not reproduce the optimizer trajectory. Retain B as the target, including its tokenizer, configuration, chat template, and multimodal components.

1. Verify publisher digests, all tensor names, shapes, dtypes, offsets, index coverage, finite values, token-to-ID maps, and decoder layout. Stop on an unexpected mismatch. Report configuration, tokenizer and template differences separately.
2. Stream every tensor on CPU. Compare matching names and coordinates, regardless of file order or sharding. Include all stored tensors in the inventory. For decoder-block comparisons exclude embeddings, shared projections, nonlanguage components and the 54 unused K/V tensors in layers 24–41 identified by Bolt's frozen shard. Report these separately.
3. Compute Google change G = B − A and NVIDIA change N = C − B. Sum squared differences in float64. Report relative size as ||G|| / ||A|| and ||N|| / ||B||. Also report the fraction of numerically changed values, each group's share of total squared change, and cosine(G, N). Undefined ratios remain blank. Group metrics pool all coordinates before division. Negative alignment alone does not establish forgetting.
4. Compare all 42 blocks and projection families. Report both absolute contributions and relative changes so large tensors do not automatically dominate the interpretation. For the per-layer token table, check the 42 slices separately. Track exact reversions to the pretrained value and changes that continue in the same direction. Rounding can conceal small changes in BF16.
5. Choose a first reversible intervention only after inspecting this inventory. Never use benchmark answers to select layers. Require the original B, full C and B with the proposed change under a common inference protocol before attributing any gains to particular weights. Use full benchmarks, keep run settings fixed, and distinguish matched-template and native-template evaluations. No training, inference, cloud jobs or publication in this phase.

## Interpretation

The two changes share B with opposite signs. Quantization and checkpoint noise can create negative cosine similarity. Norm changes alone do not locate reasoning or instruction-following skills. A small functional change may affect behavior more than a large change. A direct transfer to a different model family would require independent evidence of alignment.
