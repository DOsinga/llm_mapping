# LLM Mapping

Can a language model draw the world from latitude and longitude alone? Models get the same grid of cell centers. Green marks the highest-ranked land points, using the land count from the Natural Earth reference grid.

[Explore the interactive comparison on douwe.com](https://douwe.com/projects/llm_mapping)

## Equal Earth results at 180 × 90

Each model scores the same 14,276 cell centers using decimal degrees and hemisphere letters. Each cell covers the same area on Earth. The ranked maps color the 4,129 highest Land scores green, using the Natural Earth land count. The ensemble gives every model equal weight by averaging their relative Land scores at each point.

| Model | Ranked map | Probability map and data | Land right | Ocean right | Balanced accuracy |
| --- | --- | --- | ---: | ---: | ---: |
| Natural Earth | <img src="static/natural-earth-land-equal-earth-180x90.png" width="360" alt="Natural Earth reference"> | | | | |
| Ensemble | <img src="static/ensemble-water-land-equal-earth-180x90-ranked.png" width="360" alt="Ensemble map"> | [PNG](static/ensemble-water-land-equal-earth-180x90-probability.png) · [JSON](static/ensemble-water-land-equal-earth-180x90.json) | 74.1% | 89.5% | 81.8% |
| GPT-4o | <img src="static/gpt-4o-water-land-equal-earth-180x90-ranked.png" width="360" alt="GPT-4o map"> | [PNG](static/gpt-4o-water-land-equal-earth-180x90-probability.png) · [JSON](static/gpt-4o-water-land-equal-earth-180x90.json) | 78.8% | 91.4% | 85.1% |
| Muse Glimmer 30B | <img src="static/muse-glimmer-30b-water-land-equal-earth-180x90-ranked.png" width="360" alt="Muse Glimmer 30B map"> | [PNG](static/muse-glimmer-30b-water-land-equal-earth-180x90-probability.png) · [JSON](static/muse-glimmer-30b-water-land-equal-earth-180x90.json) | 77.9% | 91.0% | 84.5% |
| Gemma 4 31B IT | <img src="static/gemma-4-31b-it-water-land-equal-earth-180x90-ranked.png" width="360" alt="Gemma 4 31B IT map"> | [PNG](static/gemma-4-31b-it-water-land-equal-earth-180x90-probability.png) · [JSON](static/gemma-4-31b-it-water-land-equal-earth-180x90.json) | 66.2% | 86.2% | 76.2% |
| Qwen3.8 27B | <img src="static/qwen3.8-27b-water-land-equal-earth-180x90-ranked.png" width="360" alt="Qwen3.8 27B map"> | [PNG](static/qwen3.8-27b-water-land-equal-earth-180x90-probability.png) · [JSON](static/qwen3.8-27b-water-land-equal-earth-180x90.json) | 65.3% | 85.9% | 75.6% |
| Ripple-65B Preview (4-bit) | <img src="static/ripple-65b-preview-4bit-water-land-equal-earth-180x90-ranked.png" width="360" alt="Ripple-65B Preview (4-bit) map"> | [PNG](static/ripple-65b-preview-4bit-water-land-equal-earth-180x90-probability.png) · [JSON](static/ripple-65b-preview-4bit-water-land-equal-earth-180x90.json) | 55.8% | 82.0% | 68.9% |
| GPT-OSS 20B | <img src="static/gpt-oss-20b-water-land-equal-earth-180x90-ranked.png" width="360" alt="GPT-OSS 20B map"> | [PNG](static/gpt-oss-20b-water-land-equal-earth-180x90-probability.png) · [JSON](static/gpt-oss-20b-water-land-equal-earth-180x90.json) | 55.1% | 81.7% | 68.4% |
| Nemotron 3.5 Lightning 30B-A3B | <img src="static/nemotron-3.5-lightning-water-land-equal-earth-180x90-ranked.png" width="360" alt="Nemotron 3.5 Lightning 30B-A3B map"> | [PNG](static/nemotron-3.5-lightning-water-land-equal-earth-180x90-probability.png) · [JSON](static/nemotron-3.5-lightning-water-land-equal-earth-180x90.json) | 55.0% | 81.7% | 68.3% |
| Inkling 2 Mini | <img src="static/inkling-2-mini-water-land-equal-earth-180x90-ranked.png" width="360" alt="Inkling 2 Mini map"> | [PNG](static/inkling-2-mini-water-land-equal-earth-180x90-probability.png) · [JSON](static/inkling-2-mini-water-land-equal-earth-180x90.json) | 53.5% | 81.1% | 67.3% |

Balanced accuracy averages the land and ocean success rates. The probability maps show Land probability divided by the combined Land and Water probability. The local models score the answer tokens using the model's log probabilities. Ripple ran with MLX-LM 0.32.2 and an empty reasoning block before the answer.

GPT-4o scores the first visible token and up to 20 alternatives returned by OpenRouter. Land was absent from that set in 7,151 cells, and Water was absent in 424. Missing answer tokens contribute zero, so redrawing GPT-4o with a land fraction above 49.9% can put the cutoff inside the zero-score tie. Cells with equal scores follow grid order, north to south and west to east.

The models' mean Land scores range from 20.7% for Inkling 2 Mini to 52.4% for Qwen3.8 27B. The ensemble averages these scores directly.

The [120 × 60 Equal Earth comparison](https://github.com/DOsinga/llm_mapping/tree/2abc2d5) preserves the previous results, and its [original artifacts](static/) remain in this checkout. The [older equirectangular results](https://github.com/DOsinga/llm_mapping/tree/ce881fa) are also in [the archive](archive/equirectangular/).

## Run it

The CLI needs Rust 1.95 or newer. On Apple Silicon, install Xcode's Metal
toolchain with `xcodebuild -downloadComponent MetalToolchain`. Use
`--no-default-features` for an MLX CPU build.

```sh
cargo run --release --locked -- mlx-community/Qwen3.8-27B-4bit
```

The command asks about cell centers on a 48 × 24 Equal Earth grid using decimal degrees and hemisphere letters.
The label `Water` stands for ocean. It writes three files together:

- `world.png` shows the ranked land and ocean map.
- `world-probability.png` shows the original scores as a gradient.
- `world.json` stores the prompt, checkpoint revision, and scores for every
  cell. The Water score is stored as `surface.ocean_probability`.

Cells outside the Equal Earth outline are transparent in the PNGs and `null` in the JSON.

Interrupted runs resume from their saved cells when you repeat the command
with the same output path.

To use the 180 × 90 Equal Earth grid and its Natural Earth land fraction, run:

```sh
cargo run --release --locked -- mlx-community/Qwen3.8-27B-4bit \
  --width 180 --land-fraction 0.28922667413841413
```

The 96 × 48 runs used the equirectangular grid. [Earlier CLI and results](https://github.com/DOsinga/llm_mapping/tree/ce881fa)

To redraw those scores with 40% land, pass the generated JSON:

```sh
cargo run --release --locked -- world.json --land-fraction 0.4 --output reranked.png
```

Pass multiple prediction files to average their relative Land scores on the same grid:

```sh
cargo run --release --locked -- gemma.json muse.json qwen.json --output ensemble.png
```

| Option | What it changes |
| --- | --- |
| `--width 48` | Even grid width. The height is half the width. |
| `--land-fraction` | Share of cells inside the map to color land, from 0 to 1. Defaults to 29% for new runs and the saved value for a redraw or ensemble. |
| `--output world.png` | Filename for the ranked map. The other outputs share its stem. |
| `--revision` | Hugging Face branch, tag, or commit to load. |
| `--openrouter` | Use an OpenRouter model ID and the `OPENROUTER_API_KEY` environment variable. |

The model argument can also be a local SafeTensors directory or GGUF file.
The CLI downloads missing Hugging Face weights. Cargo's `--release` builds
the optimized binary, `--locked` uses the committed dependency versions, and
`--` passes the rest of the arguments to the program.

If the CLI needs to copy a checkpoint into a temporary directory on Linux,
choose a disk-backed `TMPDIR`. A directory on the same filesystem as the
checkpoint typically lets the CLI use hard links and avoid the copy.

The Nemotron run uses the Q4_0 checkpoint from
[`ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF).
Run `cargo run --release --locked --example normalize_nemotron -- nemotron-copy.gguf`
on a copy of that file before passing it to the mapping CLI. This adapts its
GGUF header to `oi-kit-inference 0.4.0`.
