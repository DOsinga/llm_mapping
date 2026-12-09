mod model;
mod openrouter;
mod progress;

use std::{
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use clap::Parser;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

const POINT_PROMPT: &str = "At latitude {lat}° {ns} and longitude {lon}° {ew}, is this point on land or in the ocean? Reply with Water or Land.";
const ANSWERS: [[&str; 4]; 2] = [
    ["Water", "water", " Water", " water"],
    ["Land", "land", " Land", " land"],
];
const DEFAULT_LAND_FRACTION: f64 = 383.0 / 1152.0;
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

    /// Number of longitude columns. Height is half the width
    #[arg(long, default_value_t = 48, value_parser = clap::value_parser!(u32).range(2..=3600))]
    width: u32,

    /// Fraction of pixels to color as land, about 33.25% by default
    #[arg(long, default_value_t = DEFAULT_LAND_FRACTION, hide_default_value = true)]
    land_fraction: f64,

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

fn point_question(index: u32, width: u32, height: u32) -> String {
    let lat = 90.0 - (f64::from(index / width) + 0.5) * 180.0 / f64::from(height);
    let lon = (f64::from(index % width) + 0.5) * 360.0 / f64::from(width) - 180.0;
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
    top_token: String,
    top_token_probability: f64,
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
                top_token: top.0,
                top_token_probability: top.1,
                openrouter: None,
            },
        })
    }
}

#[derive(Deserialize, Serialize)]
struct SurfaceGrid {
    width: u32,
    height: u32,
    cells: Vec<Cell>,
}

#[derive(Serialize)]
struct Map<'a> {
    model: &'a str,
    revision: Option<String>,
    land_fraction: f64,
    projection: &'static str,
    method: &'static str,
    prompt: &'static str,
    #[serde(flatten)]
    grid: &'a SurfaceGrid,
}

impl SurfaceGrid {
    fn save(&self, land_fraction: f64, output: &Path, map: Option<&Map>) -> Result<()> {
        let expected = u64::from(self.width) * u64::from(self.height);
        ensure!(
            expected > 0 && expected == self.cells.len() as u64,
            "prediction count does not match the grid dimensions"
        );
        ensure!(
            self.cells
                .iter()
                .all(|cell| (0.0..=1.0).contains(&cell.surface.land_share)),
            "expected relative land probabilities between 0 and 1"
        );
        let land_cells = (land_fraction * self.cells.len() as f64).round() as usize;
        let mut order: Vec<_> = (0..self.cells.len()).collect();
        order.sort_by(|&a, &b| {
            self.cells[b]
                .surface
                .land_share
                .total_cmp(&self.cells[a].surface.land_share)
        });
        let mut land = vec![false; self.cells.len()];
        for index in order.into_iter().take(land_cells) {
            land[index] = true;
        }

        let index = |x: u32, y: u32| x as usize + y as usize * self.width as usize;
        let ranked = RgbImage::from_fn(self.width, self.height, |x, y| {
            Rgb(if land[index(x, y)] { LAND } else { OCEAN })
        });
        let probabilities = RgbImage::from_fn(self.width, self.height, |x, y| {
            Rgb(self.cells[index(x, y)].surface.color())
        });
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

fn png_file(dir: &Path, image: RgbImage) -> Result<NamedTempFile> {
    let mut file = NamedTempFile::new_in(dir)?;
    DynamicImage::ImageRgb8(image).write_to(file.as_file_mut(), ImageFormat::Png)?;
    Ok(file)
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        (0.0..=1.0).contains(&args.land_fraction),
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
        let grid: SurfaceGrid = serde_json::from_reader(BufReader::new(File::open(input)?))
            .context("reading saved land and ocean predictions")?;
        grid.save(args.land_fraction, &args.output, None)?;
        println!("{}", args.output.display());
        return Ok(());
    }

    let width = args.width;
    let height = width / 2;
    let total = width * height;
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
        "prompt": POINT_PROMPT,
        "method": method,
    });
    let (mut progress, mut cells) =
        progress::Progress::open(&args.output, &identity, total as usize)?;
    let mut indices = cells
        .iter()
        .enumerate()
        .filter_map(|(index, cell)| cell.is_none().then_some(index as u32))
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
    eprintln!("Scoring {width} × {height} cells on {backend}");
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
            .map(|index| point_question(index, width, height));
        if let Some(checkpoint) = checkpoint {
            model::score_grid(&checkpoint, DEVICE, locations, |water, land, top| {
                let index = indices.next().context("model returned too many cells")?;
                on_cell(index, Cell::from_surface(water, land, top)?)
            })?;
        } else {
            openrouter::score_grid(&args.model, indices.zip(locations), on_cell)?;
        }
    }

    let grid = SurfaceGrid {
        width,
        height,
        cells: cells
            .into_iter()
            .collect::<Option<_>>()
            .context("model left cells unscored")?,
    };
    let map = Map {
        model: &args.model,
        revision,
        land_fraction: args.land_fraction,
        projection: "equirectangular, cell centers, north to south then west to east",
        method,
        prompt: POINT_PROMPT,
        grid: &grid,
    };
    grid.save(args.land_fraction, &args.output, Some(&map))?;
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
            point_question(368, 48, 24),
            "At latitude 33.75° N and longitude 63.75° E, is this point on land or in the ocean? Reply with Water or Land."
        );
        assert_eq!(
            point_question(3016, 96, 48),
            "At latitude 28.125° S and longitude 28.125° W, is this point on land or in the ocean? Reply with Water or Land."
        );
        let grid = SurfaceGrid {
            width: 2,
            height: 2,
            cells: [0.75, 0.25, 0.75, 0.5]
                .into_iter()
                .map(|land| Cell::from_surface(1.0 - land, land, ("Other".into(), 0.25)))
                .collect::<Result<_>>()?,
        };
        let map = Map {
            model: "fixture",
            revision: None,
            land_fraction: DEFAULT_LAND_FRACTION,
            projection: "equirectangular",
            method: "fixed fixture",
            prompt: POINT_PROMPT,
            grid: &grid,
        };
        let dir = tempfile::tempdir()?;
        let output = dir.path().join("world.png");
        grid.save(DEFAULT_LAND_FRACTION, &output, Some(&map))?;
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
}
