# LLM Mapping

Can a language model draw the world from latitude and longitude alone? Every
model gets the same 1,152 cell centers and is asked whether each point lies on
land or in the ocean. Green marks its 383 highest-ranked land points, matching
the land count in the reference grid. Blue marks the other 769.

[Explore the interactive comparison on douwe.com](https://douwe.com/projects/llm_mapping)

## Results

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
toolchain with `xcodebuild -downloadComponent MetalToolchain`. The Rust runner
uses `oi-kit-inference` for local models. Use `--no-default-features` for an
MLX CPU build.

```sh
cargo run --release --locked -- mlx-community/Qwen3.8-27B-4bit \
  --revision b935172e4bb5dcd0543774a34748fb92422e3027 \
  --land-ocean --water-label --cell-centers --width 48 --height 24 --output water.png

cargo run --release --locked -- water.json --land-cells 383 --output ranked.png
```

- `--release` builds the optimized binary. `--locked` uses the dependency
  versions in `Cargo.lock`. Arguments after `--` go to `llm_mapping`.
- The model ID selects Qwen. `--revision` pins the exact checkpoint.
- `--land-ocean` selects the two-answer task. `--water-label` asks for
  `Water` or `Land`, with Water standing for ocean. The runner scores
  capitalized and lowercase spellings with and without a leading space.
- `--cell-centers` asks about the midpoint of each grid cell.
  `--width 48 --height 24` makes a grid of 1,152 points.
- `--output water.png` writes the probability map and `water.json`. The
  JSON stores the Water score as `surface.ocean_probability`.
- `--land-cells 383` reads `water.json` and colors the 383 highest land
  scores green, matching the reference grid. `--output ranked.png` writes
  the ranked map and `ranked-probability.png`.

The model argument also accepts a local SafeTensors directory or GGUF file.
The CLI looks up Hugging Face models in the local cache and downloads missing
weights. Use `--openrouter` with an OpenRouter model ID and set
`OPENROUTER_API_KEY` for remote runs. Run with `--help` for grid size,
elevation, and scan order options.

The Nemotron run uses the Q4_0 checkpoint from
[`ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF).
Run `cargo run --release --locked --example normalize_nemotron -- nemotron-copy.gguf`
on a copy of that file before passing it to the mapping CLI. This adapts its
GGUF header to `oi-kit-inference 0.4.0`.
