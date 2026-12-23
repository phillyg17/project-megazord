# Reproduce the weight comparison

The two subsequent releases total about 32 GB. Keep local weights out of source control. The [lock file](../../checkpoints.json) pins all three public repositories, revision IDs, sizes and digests. Large files use SHA-256 and small Git files use their Git blob IDs. A copy of `google/gemma-4-E4B` in `../gemma-4-E4B` is reused if present. Set `MEGAZORD_BASE` to the location of an existing base checkpoint to override that path.

From the MEGAZORD directory on macOS or Linux, use Python 3.10+ with NumPy. The comparison reads local files only. The fetch command is the only network step.

```sh
python3 scripts/checkpoints.py --fetch
python3 -m unittest discover -s tests -v
python3 scripts/compare.py
python3 scripts/patches.py
python3 scripts/verify_report.py
```

The last command checks the tables, candidate ranking and [patch metadata](patches.json) with standard-library Python. It runs without the checkpoints. To render the chart, install Matplotlib and run `python3 scripts/plot.py`.

The patch builder saves `middle.npz` and `early.npz` in the ignored `models/patches/` directory. Each file stores four XOR masks over the original BF16 bits. In [patches.py](../../scripts/patches.py), `transform(name, weights)` takes a mapping from tensor names to contiguous little-endian uint16 views of Gemma-IT weights. It returns only the four replacement tensors. Apply `transform(name, replacements, undo=True)` to restore the originals. The builder checks both directions against the actual checkpoints and validates SHA-256 hashes on every transformation. The masks require these exact BF16 weights. Apply them before quantization. Neither source checkpoint is modified.

The optional `python3 scripts/check_inputs.py` requires Jinja2, Hugging Face Tokenizers and the IFEval and IFBench prompt files in the neighboring LFM3 project. Exact dataset digests and library versions are in [input_checks.json](input_checks.json). The script renders each single-turn prompt twice with thinking disabled and enabled. It also renders two synthetic tool conversations. It performs no generation or scoring.

## Column guide

| Field | Meaning |
|---|---|
| `n` | Number of stored BF16 values in the group |
| `a2`, `b2`, `c2` | Sum of squared weights for pretrained, instruction-tuned and Bolt checkpoints |
| `g2`, `n2` | Sum of squared changes from pretrained to IT and from IT to Bolt |
| `g_relative_l2`, `n_relative_l2` | Size of the change divided by the norm of the starting weights |
| `g_changed`, `n_changed` | Number of numerically distinct values compared with the previous release |
| `both_changed`, `same_direction`, `reverted` | Counts of entries changed twice, moving the same way twice, and returning exactly to the original value after changing |
| `dot`, `delta_cosine` | Inner product of the two changes, and that product divided by both change norms |
| `bn`, `n_parallel_fraction` | Inner product of IT weights with the Bolt change and the share of squared Bolt change explained by scalar rescaling of IT weights |
| `*_share_total`, `*_share_blocks` | Share of squared change across the whole checkpoint or just the active decoder blocks |

Blank ratios have zero denominators. Numerical changes are calculated in float32 after lossless conversion of the stored BF16 values. Sums accumulate in float64. Each weight contributes once to [components.csv](components.csv). Decoder-only tables and the packed embedding breakdown provide other views of those same values. Do not add them to the component totals.

## Source checkpoints

- [Google Gemma 4 E4B pretrained](https://huggingface.co/google/gemma-4-E4B/tree/11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd)
- [Google Gemma 4 E4B-IT](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c)
- [NVIDIA Nemotron 3.5 Bolt E4B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16/tree/45cdd367821cb229f1484dfa665954f738f710dc)

The [NVIDIA model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16) documents continued training from E4B-IT. The frozen K/V shard in that release maps exactly to the 54 stored tensors in the decoder's shared tail. The [Gemma 4 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py) explains K/V sharing and per-layer embedding layout.
