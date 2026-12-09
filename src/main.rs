mod model;
mod openrouter;
mod progress;
mod projection;

use std::{
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use clap::Parser;
use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

const POINT_PROMPT: &str = "At latitude {lat}° {ns} and longitude {lon}° {ew}, is this point on land or in the ocean? Reply with Water or Land.";
const ANSWERS: [[&str; 4]; 2] = [
    ["Water", "water", " Water", " water"],
    ["Land", "land", " Land", " land"],
];
const DEFAULT_LAND_FRACTION: f64 = 0.29;
const DEVICE: &str = if cfg!(feature = "metal") {
    "metal:0"
} else {
    "cpu:0"
};
const OCEAN: [u8; 3] = [25, 52, 77];
const EVEN: [u8; 3] = [227, 226, 214];
const LAND: [u8; 3] = [52, 139, 110];

#[derive(Parser)]
#[command(version, about = "Map land and ocean from a language model's guesses")]
struct Args {
    /// Model ID, local checkpoint, or prediction JSON to redraw
    model: String,

    /// Extra prediction JSONs to average with the first
    predictions: Vec<PathBuf>,

    /// Even width of the Equal Earth grid. Height is half the width
    #[arg(long, default_value_t = 48, value_parser = clap::value_parser!(u32).range(2..=3600))]
    width: u32,

    /// Land fraction inside the map (saved fraction for a redraw, otherwise 29%)
    #[arg(long)]
    land_fraction: Option<f64>,

    /// Ranked PNG path. The probability PNG and new JSON use this stem
    #[arg(short, long, default_value = "world.png")]
    output: PathBuf,

    /// Hugging Face branch, tag, or commit
    #[arg(long, default_value = "main")]
    revision: String,

    /// Use an OpenRouter model ID and OPENROUTER_API_KEY
    #[arg(long)]
    openrouter: bool,
}

fn point_question([lat, lon]: [f64; 2]) -> String {
    POINT_PROMPT
        .replace("{lat}", &decimal(lat.abs()))
        .replace("{ns}", if lat < 0.0 { "S" } else { "N" })
        .replace("{lon}", &decimal(lon.abs()))
        .replace("{ew}", if lon < 0.0 { "W" } else { "E" })
}

fn decimal(value: f64) -> String {
    format!("{value:.4}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .into()
}

#[derive(Deserialize, Serialize)]
struct Surface {
    ocean_probability: f64,
    land_probability: f64,
    land_share: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_token: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_token_probability: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    openrouter: Option<openrouter::TokenCoverage>,
}

impl Surface {
    fn color(&self) -> [u8; 3] {
        let offset = (self.land_share - 0.5) * 2.0;
        let endpoint = if offset > 0.0 { LAND } else { OCEAN };
        let t = offset.abs();
        std::array::from_fn(|i| {
            (f64::from(EVEN[i]) * (1.0 - t) + f64::from(endpoint[i]) * t).round() as u8
        })
    }
}

#[derive(Deserialize, Serialize)]
struct Cell {
    surface: Surface,
}

impl Cell {
    fn from_surface(
        ocean_probability: f64,
        land_probability: f64,
        top: (String, f64),
    ) -> Result<Self> {
        let land_share = land_probability / (ocean_probability + land_probability);
        ensure!(
            (0.0..=1.0).contains(&land_share)
                && ocean_probability >= 0.0
                && land_probability >= 0.0,
            "model returned invalid surface probabilities"
        );
        Ok(Self {
            surface: Surface {
                ocean_probability,
                land_probability,
                land_share,
                top_token: Some(top.0),
                top_token_probability: Some(top.1),
                openrouter: None,
            },
        })
    }
}

#[derive(Deserialize, Serialize)]
struct SurfaceGrid {
    width: u32,
    height: u32,
    cells: Vec<Option<Cell>>,
}

#[derive(Deserialize)]
struct SavedMap {
    model: Option<String>,
    projection: Option<String>,
    prompt: Option<String>,
    land_fraction: Option<f64>,
    #[serde(flatten)]
    grid: SurfaceGrid,
}

impl SavedMap {
    fn read(path: &Path) -> Result<Self> {
        let saved: Self = serde_json::from_reader(BufReader::new(File::open(path)?))
            .with_context(|| format!("reading predictions from {}", path.display()))?;
        ensure!(
            saved
                .grid
                .cells
                .iter()
                .flatten()
                .all(|cell| (0.0..=1.0).contains(&cell.surface.land_share)),
            "{} contains invalid Land scores",
            path.display()
        );
        Ok(saved)
    }
}

#[derive(Serialize)]
struct Map<'a> {
    model: &'a str,
    revision: Option<String>,
    land_fraction: f64,
    projection: &'a str,
    method: &'static str,
    prompt: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    members: Option<&'a [String]>,
    #[serde(flatten)]
    grid: &'a SurfaceGrid,
}

impl SurfaceGrid {
    fn save(&self, land_fraction: f64, output: &Path, map: Option<&Map>) -> Result<()> {
        ensure!(
            (0.0..=1.0).contains(&land_fraction),
            "land fraction must be between 0 and 1"
        );
        let expected = u64::from(self.width) * u64::from(self.height);
        ensure!(
            expected > 0 && expected == self.cells.len() as u64,
            "prediction count does not match the grid dimensions"
        );
        let mut order: Vec<_> = self
            .cells
            .iter()
            .enumerate()
            .filter_map(|(index, cell)| cell.as_ref().map(|cell| (index, cell.surface.land_share)))
            .collect();
        ensure!(
            !order.is_empty(),
            "expected at least one cell inside the map"
        );
        ensure!(
            order.iter().all(|(_, share)| (0.0..=1.0).contains(share)),
            "expected relative land probabilities between 0 and 1"
        );
        let land_cells = (land_fraction * order.len() as f64).round() as usize;
        let has_mask = order.len() != self.cells.len();
        order.sort_by(|(_, a), (_, b)| b.total_cmp(a));
        let mut land = vec![false; self.cells.len()];
        for (index, _) in order.into_iter().take(land_cells) {
            land[index] = true;
        }

        let render = |paint: &dyn Fn(usize, &Surface) -> [u8; 3]| {
            let pixels = RgbaImage::from_fn(self.width, self.height, |x, y| {
                let index = (x + y * self.width) as usize;
                let Some(cell) = &self.cells[index] else {
                    return Rgba([0; 4]);
                };
                let [r, g, b] = paint(index, &cell.surface);
                Rgba([r, g, b, 255])
            });
            let image = DynamicImage::ImageRgba8(pixels);
            if has_mask {
                image
            } else {
                DynamicImage::ImageRgb8(image.into_rgb8())
            }
        };
        let ranked = render(&|index, _| if land[index] { LAND } else { OCEAN });
        let probabilities = render(&|_, surface| surface.color());
        let dir = output
            .parent()
            .filter(|dir| !dir.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        std::fs::create_dir_all(dir)?;
        let probability_path = output.with_file_name(format!(
            "{}-probability.png",
            output
                .file_stem()
                .context("output needs a filename")?
                .to_string_lossy()
        ));
        let ranked = png_file(dir, ranked)?;
        let probabilities = png_file(dir, probabilities)?;
        if let Some(map) = map {
            let mut json = NamedTempFile::new_in(dir)?;
            let mut writer = BufWriter::new(json.as_file_mut());
            serde_json::to_writer(&mut writer, map)?;
            writer.flush()?;
            drop(writer);
            json.persist(output.with_extension("json"))?;
        }
        probabilities.persist(probability_path)?;
        ranked.persist(output)?;
        Ok(())
    }
}

fn average_maps(first: SavedMap, others: &[PathBuf], fraction: f64, output: &Path) -> Result<()> {
    let SavedMap {
        model,
        projection,
        prompt,
        grid: SurfaceGrid {
            width,
            height,
            cells,
        },
        ..
    } = first;
    let projection = projection
        .as_deref()
        .context("missing projection in the first map")?;
    let prompt = prompt
        .as_deref()
        .context("missing prompt in the first map")?;
    let mut members = vec![model.context("missing model name in the first map")?];
    let mut sums: Vec<_> = cells
        .into_iter()
        .map(|cell| cell.map(|cell| cell.surface.land_share))
        .collect();
    for path in others {
        let next = SavedMap::read(path)?;
        ensure!(
            next.projection.as_deref() == Some(projection)
                && next.prompt.as_deref() == Some(prompt)
                && next.grid.width == width
                && next.grid.height == height
                && next.grid.cells.len() == sums.len(),
            "{} must use the same grid and prompt as the first map",
            path.display()
        );
        members.push(next.model.context("missing model name")?);
        for (sum, cell) in sums.iter_mut().zip(next.grid.cells) {
            match (sum, cell) {
                (Some(sum), Some(cell)) => *sum += cell.surface.land_share,
                (None, None) => {}
                _ => anyhow::bail!("{} has a different map outline", path.display()),
            }
        }
    }
    let grid = SurfaceGrid {
        width,
        height,
        cells: sums
            .into_iter()
            .map(|sum| {
                sum.map(|sum| {
                    let land_share = sum / members.len() as f64;
                    Cell {
                        surface: Surface {
                            ocean_probability: 1.0 - land_share,
                            land_probability: land_share,
                            land_share,
                            top_token: None,
                            top_token_probability: None,
                            openrouter: None,
                        },
                    }
                })
            })
            .collect(),
    };
    let map = Map {
        model: "Ensemble",
        revision: None,
        land_fraction: fraction,
        projection,
        method: "mean relative Land score across the member models",
        prompt,
        members: Some(&members),
        grid: &grid,
    };
    grid.save(fraction, output, Some(&map))
}

fn png_file(dir: &Path, image: DynamicImage) -> Result<NamedTempFile> {
    let mut file = NamedTempFile::new_in(dir)?;
    image.write_to(file.as_file_mut(), ImageFormat::Png)?;
    Ok(file)
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.land_fraction
            .is_none_or(|value| (0.0..=1.0).contains(&value)),
        "land fraction must be between 0 and 1"
    );
    ensure!(
        args.output
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("png")),
        "output must end in .png"
    );
    let input = Path::new(&args.model);
    if input
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        && !args.openrouter
    {
        let saved = SavedMap::read(input)?;
        let fraction = args
            .land_fraction
            .or(saved.land_fraction)
            .unwrap_or(DEFAULT_LAND_FRACTION);
        if args.predictions.is_empty() {
            saved.grid.save(fraction, &args.output, None)?;
        } else {
            average_maps(saved, &args.predictions, fraction, &args.output)?;
        }
        println!("{}", args.output.display());
        return Ok(());
    }
    ensure!(
        args.predictions.is_empty(),
        "averaging requires saved prediction JSONs"
    );

    let width = args.width;
    ensure!(width.is_multiple_of(2), "grid width must be even");
    let height = width / 2;
    let fraction = args.land_fraction.unwrap_or(DEFAULT_LAND_FRACTION);
    let centers = projection::cell_centers(width, height);
    let total = centers.iter().flatten().count() as u32;
    let (checkpoint, revision, method) = if args.openrouter {
        (
            None,
            None,
            "first visible token from OpenRouter; sums include only the returned answer variants",
        )
    } else {
        let (path, revision) = model::resolve(&args.model, &args.revision)?;
        (
            Some(path),
            revision,
            "full-vocabulary probabilities multiplied along each answer variant and summed",
        )
    };
    let identity = serde_json::json!({
        "model": args.model,
        "revision": revision,
        "width": width,
        "height": height,
        "projection": projection::NAME,
        "prompt": POINT_PROMPT,
        "method": method,
    });
    let (mut progress, mut cells) =
        progress::Progress::open(&args.output, &identity, centers.len())?;
    let mut indices = cells
        .iter()
        .enumerate()
        .filter_map(|(index, cell)| {
            (centers[index].is_some() && cell.is_none()).then_some(index as u32)
        })
        .collect::<Vec<_>>()
        .into_iter();
    let mut scored = total - indices.len() as u32;
    if scored > 0 {
        eprintln!("Resuming with {scored}/{total} cells already scored");
    }
    let backend = if args.openrouter {
        "OpenRouter"
    } else {
        DEVICE
    };
    eprintln!("Scoring {total} points on a {width} × {height} Equal Earth grid on {backend}");
    let start = Instant::now();
    let mut on_cell = |index: u32, cell: Cell| {
        progress.record(index, &cell)?;
        cells[index as usize] = Some(cell);
        scored += 1;
        if scored % (width * (height / 10).max(1)) == 0 || scored == total {
            eprintln!(
                "{scored}/{total} cells ({:.1}s)",
                start.elapsed().as_secs_f64()
            );
        }
        Ok(())
    };
    if indices.len() != 0 {
        let locations = indices
            .clone()
            .map(|index| point_question(centers[index as usize].unwrap()));
        if let Some(checkpoint) = checkpoint {
            model::score_grid(&checkpoint, DEVICE, locations, |water, land, top| {
                let index = indices.next().context("model returned too many cells")?;
                on_cell(index, Cell::from_surface(water, land, top)?)
            })?;
        } else {
            openrouter::score_grid(&args.model, indices.zip(locations), on_cell)?;
        }
    }

    ensure!(
        centers
            .iter()
            .zip(&cells)
            .all(|(point, cell)| point.is_some() == cell.is_some()),
        "model scores do not cover the map outline"
    );
    let grid = SurfaceGrid {
        width,
        height,
        cells,
    };
    let map = Map {
        model: &args.model,
        revision,
        land_fraction: fraction,
        projection: projection::NAME,
        method,
        prompt: POINT_PROMPT,
        members: None,
        grid: &grid,
    };
    grid.save(fraction, &args.output, Some(&map))?;
    progress.finish()?;
    println!("{}", args.output.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_and_redraws_the_ranked_grid() -> Result<()> {
        assert_eq!(
            point_question([33.75, 63.75]),
            "At latitude 33.75° N and longitude 63.75° E, is this point on land or in the ocean? Reply with Water or Land."
        );
        assert_eq!(
            point_question([-28.125, -28.125]),
            "At latitude 28.125° S and longitude 28.125° W, is this point on land or in the ocean? Reply with Water or Land."
        );
        let grid = SurfaceGrid {
            width: 2,
            height: 2,
            cells: [0.75, 0.25, 0.75, 0.5]
                .into_iter()
                .map(|land| Cell::from_surface(1.0 - land, land, ("Other".into(), 0.25)).map(Some))
                .collect::<Result<_>>()?,
        };
        let map = Map {
            model: "fixture",
            revision: None,
            land_fraction: 0.3,
            projection: "equirectangular",
            method: "fixed fixture",
            prompt: POINT_PROMPT,
            members: None,
            grid: &grid,
        };
        let dir = tempfile::tempdir()?;
        let output = dir.path().join("world.png");
        grid.save(0.3, &output, Some(&map))?;
        let pixels = image::open(&output)?.into_rgb8().into_raw();
        assert_eq!(pixels, [LAND, OCEAN, OCEAN, OCEAN].concat());
        let probabilities = image::open(dir.path().join("world-probability.png"))?.into_rgb8();
        assert_eq!(probabilities.get_pixel(0, 0).0, [140, 183, 162]);
        assert_eq!(probabilities.get_pixel(1, 1).0, EVEN);

        let saved: SurfaceGrid =
            serde_json::from_reader(File::open(output.with_extension("json"))?)?;
        let redraw = dir.path().join("redraw.png");
        saved.save(0.5, &redraw, None)?;
        assert_eq!(
            image::open(redraw)?.into_rgb8().into_raw(),
            [LAND, OCEAN, LAND, OCEAN].concat()
        );
        Ok(())
    }

    #[test]
    fn averages_equal_earth_maps_inside_the_outline() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let first = dir.path().join("first.json");
        let second = dir.path().join("second.json");
        for (path, model, values) in [
            (&first, "first", [0.8, 0.9, 0.2]),
            (&second, "second", [0.8, 0.1, 0.6]),
        ] {
            let mut cells = vec![None];
            for land in values {
                cells.push(Some(Cell::from_surface(
                    1.0 - land,
                    land,
                    ("Land".into(), land),
                )?));
            }
            serde_json::to_writer(
                File::create(path)?,
                &serde_json::json!({
                    "model": model,
                    "width": 2,
                    "height": 2,
                    "projection": projection::NAME,
                    "prompt": POINT_PROMPT,
                    "cells": cells,
                }),
            )?;
        }
        let output = dir.path().join("average.png");
        average_maps(SavedMap::read(&first)?, &[second], 0.4, &output)?;
        let ranked = image::open(&output)?.into_rgba8();
        assert_eq!(ranked.get_pixel(0, 0).0, [0; 4]);
        assert_eq!(ranked.get_pixel(1, 0).0, [52, 139, 110, 255]);
        assert_eq!(ranked.get_pixel(0, 1).0, [25, 52, 77, 255]);
        let report: serde_json::Value =
            serde_json::from_reader(File::open(output.with_extension("json"))?)?;
        assert_eq!(report["members"], serde_json::json!(["first", "second"]));
        assert_eq!(report["cells"][2]["surface"]["land_share"], 0.5);
        Ok(())
    }
}
