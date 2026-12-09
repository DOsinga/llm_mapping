# LLM Mapping

Can a language model draw the world from latitude and longitude alone? Models get the same grid of cell centers. Green marks the highest-ranked land points, using the land count from the Natural Earth reference grid.

[Explore the interactive comparison on douwe.com](https://douwe.com/projects/llm_mapping)

## Results at 96 × 48

The runs use 4,608 cell centers and the answer labels Water and Land. The ranked maps use the Natural Earth reference count of 1,514 land cells.

Gemma scored 78.4% using hemisphere letters. GPT-4o led the signed-coordinate runs at 75.6%.

| Model | Ranked map | Probability map and data | Land right | Ocean right | Balanced accuracy |
| --- | --- | --- | ---: | ---: | ---: |
| Natural Earth | <img src="static/natural-earth-land-centers-96x48.png" width="240" alt="Natural Earth reference map"> | | | | |
| Qwen3.8 27B | <img src="static/qwen3.8-27b-water-land-centers-96x48-ranked.png" width="240" alt="Qwen3.8 27B map"> | [PNG](static/qwen3.8-27b-water-land-centers-96x48-probability.png) · [JSON](static/qwen3.8-27b-water-land-centers-96x48.json) | 55.7% | 78.3% | 67.0% |
| Gemma 4 31B IT (hemisphere letters) | <img src="static/gemma-4-31b-it-water-land-centers-96x48-hemispheres-ranked.png" width="240" alt="Gemma 4 31B IT map using hemisphere letters"> | [PNG](static/gemma-4-31b-it-water-land-centers-96x48-hemispheres-probability.png) · [JSON](static/gemma-4-31b-it-water-land-centers-96x48-hemispheres.json) | 71.0% | 85.8% | 78.4% |
| Muse Glimmer 30B | <img src="static/muse-glimmer-30b-water-land-centers-96x48-ranked.png" width="240" alt="Muse Glimmer 30B map"> | [PNG](static/muse-glimmer-30b-water-land-centers-96x48-probability.png) · [JSON](static/muse-glimmer-30b-water-land-centers-96x48.json) | 64.7% | 82.7% | 73.7% |
| Nemotron 3.5 Lightning | <img src="static/nemotron-3.5-lightning-water-land-centers-96x48-ranked.png" width="240" alt="Nemotron 3.5 Lightning map"> | [PNG](static/nemotron-3.5-lightning-water-land-centers-96x48-probability.png) · [JSON](static/nemotron-3.5-lightning-water-land-centers-96x48.json) | 53.3% | 77.1% | 65.2% |
| GPT-OSS 20B | <img src="static/gpt-oss-20b-water-land-centers-96x48-ranked.png" width="240" alt="GPT-OSS 20B map"> | [PNG](static/gpt-oss-20b-water-land-centers-96x48-probability.png) · [JSON](static/gpt-oss-20b-water-land-centers-96x48.json) | 54.5% | 77.7% | 66.1% |
| Inkling 2 Mini | <img src="static/inkling-2-mini-water-land-centers-96x48-ranked.png" width="240" alt="Inkling 2 Mini map"> | [PNG](static/inkling-2-mini-water-land-centers-96x48-probability.png) · [JSON](static/inkling-2-mini-water-land-centers-96x48.json) | 48.7% | 74.9% | 61.8% |
| GPT-4o | <img src="static/gpt-4o-water-land-centers-96x48-ranked.png" width="240" alt="GPT-4o map"> | [PNG](static/gpt-4o-water-land-centers-96x48-probability.png) · [JSON](static/gpt-4o-water-land-centers-96x48.json) | 67.2% | 83.9% | 75.6% |
| Ripple-65B Preview (4-bit) | <img src="static/ripple-65b-preview-4bit-water-land-centers-96x48-ranked.png" width="240" alt="Ripple-65B Preview map"> | [PNG](static/ripple-65b-preview-4bit-water-land-centers-96x48-probability.png) · [JSON](static/ripple-65b-preview-4bit-water-land-centers-96x48.json) | 49.3% | 75.2% | 62.3% |

Ripple ran locally with MLX-LM 0.32.2 and scored the answer tokens after an empty reasoning block. [4-bit MLX checkpoint](https://huggingface.co/frogggias/Ripple-65B-Preview-MLX-4bit/tree/4a33b33f043f41a51ae7236edd440d64cfa7cc94)

### What changed at the higher resolution?

Doubling the grid produced four times as many points. In the signed-coordinate Water/Land runs, Nemotron scored higher on the finer grid, while Gemma and Muse each fell by about one percentage point.

| Model | 48 × 24 balanced accuracy | 96 × 48 balanced accuracy |
| --- | ---: | ---: |
| Gemma 4 31B IT | [71.6%](static/gemma-4-31b-it-water-land-centers-48x24.json) | 70.4% |
| Muse Glimmer 30B | [74.8%](static/muse-glimmer-30b-water-land-centers-48x24.json) | 73.7% |
| Nemotron 3.5 Lightning | [61.9%](static/nemotron-3.5-lightning-water-land-centers-48x24.json) | 65.2% |

## Diagonal streaks

Several models scored inland points unusually low for land when latitude and longitude shared the same magnitude. Gemma’s relative land score at one point rose from 0.07% to 99.97% when the prompt used `65.625° N, 65.625° E`. The two Gemma maps use the same checkpoint, grid centers, answer choices, and land count.

| Coordinate format | Ranked map | Probability map and data | Balanced accuracy |
| --- | --- | --- | ---: |
| Signed decimal degrees | <img src="static/gemma-4-31b-it-water-land-centers-96x48-ranked.png" width="240" alt="Gemma map using signed decimal degrees"> | [PNG](static/gemma-4-31b-it-water-land-centers-96x48-probability.png) · [JSON](static/gemma-4-31b-it-water-land-centers-96x48.json) | 70.4% |
| Decimal degrees with hemisphere letters | <img src="static/gemma-4-31b-it-water-land-centers-96x48-hemispheres-ranked.png" width="240" alt="Gemma map using decimal degrees and hemisphere letters"> | [PNG](static/gemma-4-31b-it-water-land-centers-96x48-hemispheres-probability.png) · [JSON](static/gemma-4-31b-it-water-land-centers-96x48-hemispheres.json) | 78.4% |

Among 24 land cells on the two diagonals with at least six land neighbors, Gemma went from ranking 5 as land to ranking 20 as land.

## Earlier results at 48 × 24

This table uses the answer labels Ocean and Land. The 96 × 48 runs use Water and Land.

| Model | Ranked map | Probability map and data | Land right | Ocean right | Balanced accuracy |
| --- | --- | --- | ---: | ---: | ---: |
| Natural Earth | <img src="static/natural-earth-land-centers-48x24.png" width="240" alt="Natural Earth reference map"> | [Land polygons](https://www.naturalearthdata.com/downloads/110m-physical-vectors/110m-land/) | | | |
| Qwen3.8 27B | <img src="static/qwen3.8-27b-land-ocean-centers-48x24-ranked.png" width="240" alt="Qwen map"> | [PNG](static/qwen3.8-27b-land-ocean-centers-48x24-probability.png) · [JSON](static/qwen3.8-27b-land-ocean-centers-48x24.json) | 51.2% | 75.7% | 63.4% |
| Gemma 4 31B IT | <img src="static/gemma-4-31b-it-land-ocean-centers-48x24-ranked.png" width="240" alt="Gemma map"> | [PNG](static/gemma-4-31b-it-land-ocean-centers-48x24-probability.png) · [JSON](static/gemma-4-31b-it-land-ocean-centers-48x24.json) | 63.4% | 81.8% | 72.6% |
| Muse Glimmer 30B | <img src="static/muse-glimmer-30b-land-ocean-centers-48x24-ranked.png" width="240" alt="Muse Glimmer map"> | [PNG](static/muse-glimmer-30b-land-ocean-centers-48x24-probability.png) · [JSON](static/muse-glimmer-30b-land-ocean-centers-48x24.json) | 65.0% | 82.6% | 73.8% |
| Nemotron 3.5 Lightning | <img src="static/nemotron-3.5-lightning-land-ocean-centers-48x24-ranked.png" width="240" alt="Nemotron map"> | [PNG](static/nemotron-3.5-lightning-land-ocean-centers-48x24-probability.png) · [JSON](static/nemotron-3.5-lightning-land-ocean-centers-48x24.json) | 49.9% | 75.0% | 62.5% |
| GPT-OSS 20B | <img src="static/gpt-oss-20b-land-ocean-centers-48x24-ranked.png" width="240" alt="GPT-OSS map"> | [PNG](static/gpt-oss-20b-land-ocean-centers-48x24-probability.png) · [JSON](static/gpt-oss-20b-land-ocean-centers-48x24.json) | 53.3% | 76.7% | 65.0% |
| Inkling 2 Mini | <img src="static/inkling-2-mini-land-ocean-centers-48x24-ranked.png" width="240" alt="Inkling map"> | [PNG](static/inkling-2-mini-land-ocean-centers-48x24-probability.png) · [JSON](static/inkling-2-mini-land-ocean-centers-48x24.json) | 49.9% | 75.0% | 62.5% |
| GPT-4o | <img src="static/gpt-4o-land-ocean-centers-48x24-ranked.png" width="240" alt="GPT-4o map"> | [PNG](static/gpt-4o-land-ocean-centers-48x24-probability.png) · [JSON](static/gpt-4o-land-ocean-centers-48x24.json) | 68.9% | 84.5% | **76.7%** |

Balanced accuracy averages the land and ocean success rates. The probability
maps show the relative preference for Land, with cream at an even split.
GPT-4o was scored using the first-token alternatives returned by OpenRouter.
The [artifact directory](static/) also contains results from earlier experiments.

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

To use the 120 × 60 Equal Earth grid and its Natural Earth land fraction, run:

```sh
cargo run --release --locked -- mlx-community/Qwen3.8-27B-4bit \
  --width 120 --land-fraction 0.28733459357277885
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
| `--width 48` | Grid width. The height is half the width. |
| `--land-fraction` | Share of cells inside the map to color land, from 0 to 1. Defaults to 29% for new runs and the saved value for a redraw or ensemble. |
| `--output world.png` | Filename for the ranked map. The other outputs share its stem. |
| `--revision` | Hugging Face branch, tag, or commit to load. |
| `--openrouter` | Use an OpenRouter model ID and the `OPENROUTER_API_KEY` environment variable. |

The model argument can also be a local SafeTensors directory or GGUF file.
The CLI downloads missing Hugging Face weights. Cargo's `--release` builds
the optimized binary, `--locked` uses the committed dependency versions, and
`--` passes the rest of the arguments to the program.

The Nemotron run uses the Q4_0 checkpoint from
[`ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF).
Run `cargo run --release --locked --example normalize_nemotron -- nemotron-copy.gguf`
on a copy of that file before passing it to the mapping CLI. This adapts its
GGUF header to `oi-kit-inference 0.4.0`.
