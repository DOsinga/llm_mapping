mod model;
mod openrouter;

use std::{
    fmt::Write as _,
    fs::File,
    io::{BufReader, BufWriter},
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use clap::Parser;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

const SURFACE_PROMPT: &str = "A grid cell on Earth spans latitudes {south} to {north} and longitudes {west} to {east}. If you had to choose, does ocean or land cover more of this cell? Reply with {water} or Land.";
const POINT_PROMPT: &str = "At latitude {lat} and longitude {lon}, is this point on land or in the ocean? Reply with {water} or Land.";
const OCEAN: [u8; 3] = [25, 52, 77];
const EVEN: [u8; 3] = [227, 226, 214];
const LAND: [u8; 3] = [52, 139, 110];

#[derive(Parser)]
#[command(
    version,
    about = "Draw the world from a language model's geographic guesses"
)]
struct Args {
    /// Hugging Face or OpenRouter model ID, local checkpoint, or saved prediction JSON
    model: String,

    /// Score land and ocean via OpenRouter using OPENROUTER_API_KEY
    #[arg(long, requires = "land_ocean", conflicts_with = "land_cells")]
    openrouter: bool,

    /// Render a saved prediction JSON with this many land pixels
    #[arg(long)]
    land_cells: Option<usize>,

    /// Hugging Face branch, tag, or commit
    #[arg(long, default_value = "main")]
    revision: String,

    /// Number of longitude columns
    #[arg(long, default_value_t = 180, value_parser = clap::value_parser!(u32).range(2..=3600))]
    width: u32,

    /// Number of latitude rows (defaults to half the width)
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=1800))]
    height: Option<u32>,

    /// Score each column north to south before moving east to the next column
    #[arg(long)]
    column_first: bool,

    /// Shade cells by the relative next-token probabilities of Land and Ocean
    #[arg(long)]
    land_ocean: bool,

    /// Use Water as the answer label for ocean
    #[arg(long, requires = "land_ocean")]
    water_label: bool,

    /// Ask about each cell's center point
    #[arg(long, requires = "land_ocean")]
    cell_centers: bool,

    /// Scale the distance from the 50/50 color when rendering land and ocean
    #[arg(long, default_value_t = 1.0, requires = "land_ocean")]
    contrast: f64,

    /// Comma-separated elevation cutoffs in meters, from low to high
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "250,1000,2500,4500",
        allow_negative_numbers = true
    )]
    levels: Vec<i32>,

    /// PNG path. Inference also writes JSON, and --land-cells adds a probability PNG
    #[arg(short, long, default_value = "world.png")]
    output: PathBuf,

    /// MLX device (metal:0 or cpu:0)
    #[arg(long, default_value = if cfg!(feature = "metal") { "metal:0" } else { "cpu:0" })]
    device: String,
}

#[derive(Serialize)]
struct Band {
    label: char,
    name: String,
    rgb: [u8; 3],
}

fn bands(levels: &[i32]) -> Vec<Band> {
    let colors = [
        LAND,
        [140, 173, 107],
        [218, 191, 122],
        [159, 107, 71],
        [251, 240, 225],
    ];
    let mut bands = vec![Band {
        label: 'A',
        name: "Ocean".into(),
        rgb: OCEAN,
    }];
    for index in 0..=levels.len() {
        let name = match (index.checked_sub(1).map(|i| levels[i]), levels.get(index)) {
            (None, Some(upper)) => format!("Land below {upper} m"),
            (Some(lower), Some(upper)) => format!("Land from {lower} m to under {upper} m"),
            (Some(lower), None) => format!("Land at {lower} m or higher"),
            (None, None) => "Land".into(),
        };
        let stop = index as f64 / levels.len().max(1) as f64 * (colors.len() - 1) as f64;
        let lo = stop.floor() as usize;
        let hi = stop.ceil() as usize;
        let rgb = blend(colors[lo], colors[hi], stop.fract());
        bands.push(Band {
            label: char::from(b'B' + index as u8),
            name,
            rgb,
        });
    }
    bands
}

fn blend(a: [u8; 3], b: [u8; 3], t: f64) -> [u8; 3] {
    std::array::from_fn(|i| (f64::from(a[i]) * (1.0 - t) + f64::from(b[i]) * t).round() as u8)
}

fn scan_indices(width: u32, height: u32, column_first: bool) -> impl Iterator<Item = u32> + Clone {
    (0..width * height).map(move |step| {
        if column_first {
            (step % height) * width + step / height
        } else {
            step
        }
    })
}

fn coordinates(index: u32, width: u32, height: u32) -> (f64, f64) {
    let lat = 90.0 - (f64::from(index / width) + 0.5) * 180.0 / f64::from(height);
    let lon = (f64::from(index % width) + 0.5) * 360.0 / f64::from(width) - 180.0;
    (lat, lon)
}

fn decimal(value: f64) -> String {
    format!("{value:.4}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .into()
}

fn degrees(value: f64, positive: char, negative: char) -> String {
    if value == 0.0 {
        return "0°".into();
    }
    let direction = if value > 0.0 { positive } else { negative };
    format!("{}° {direction}", decimal(value.abs()))
}

fn point_question(prompt: &str, index: u32, width: u32, height: u32) -> String {
    let (lat, lon) = coordinates(index, width, height);
    prompt
        .replace("{lat}", &decimal(lat))
        .replace("{lon}", &decimal(lon))
}

fn surface_question(prompt: &str, index: u32, width: u32, height: u32) -> String {
    let north = 90.0 - f64::from(index / width) * 180.0 / f64::from(height);
    let west = -180.0 + f64::from(index % width) * 360.0 / f64::from(width);
    prompt
        .replace(
            "{south}",
            &degrees(north - 180.0 / f64::from(height), 'N', 'S'),
        )
        .replace("{north}", &degrees(north, 'N', 'S'))
        .replace("{west}", &degrees(west, 'E', 'W'))
        .replace(
            "{east}",
            &degrees(west + 360.0 / f64::from(width), 'E', 'W'),
        )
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
    fn color(&self, contrast: f64) -> [u8; 3] {
        let offset = ((self.land_share - 0.5) * 2.0 * contrast).clamp(-1.0, 1.0);
        if offset <= 0.0 {
            blend(EVEN, OCEAN, -offset)
        } else {
            blend(EVEN, LAND, offset)
        }
    }
}

#[derive(Deserialize, Serialize)]
struct Cell {
    band: usize,
    share: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    surface: Option<Surface>,
}

impl Cell {
    fn from_scores(scores: &[f32]) -> Result<Self> {
        ensure!(
            scores.iter().all(|score| score.is_finite()),
            "model returned nonfinite scores"
        );
        let (band, &max) = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .context("model returned no scores")?;
        let share = 1.0 / scores.iter().map(|score| (score - max).exp()).sum::<f32>();
        Ok(Self {
            band,
            share,
            surface: None,
        })
    }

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
            band: usize::from(land_share > 0.5),
            share: land_share.max(1.0 - land_share) as f32,
            surface: Some(Surface {
                ocean_probability,
                land_probability,
                land_share,
                top_token: top.0,
                top_token_probability: top.1,
                openrouter: None,
            }),
        })
    }
}

#[derive(Serialize)]
struct Map<'a> {
    model: &'a str,
    revision: Option<String>,
    width: u32,
    height: u32,
    column_first: bool,
    color_contrast: f64,
    levels_m: &'a [i32],
    bands: Vec<Band>,
    projection: &'static str,
    method: &'static str,
    prompt: String,
    cells: Vec<Cell>,
}

impl Map<'_> {
    fn save(&self, output: &Path) -> Result<()> {
        let dir = output_dir(output);
        std::fs::create_dir_all(dir)?;
        let map = RgbImage::from_fn(self.width, self.height, |x, y| {
            let cell = &self.cells[(x + y * self.width) as usize];
            Rgb(cell
                .surface
                .as_ref()
                .map_or(self.bands[cell.band].rgb, |surface| {
                    surface.color(self.color_contrast)
                }))
        });
        let png = png_file(dir, map)?;
        let json_path = output.with_extension("json");
        let mut json = NamedTempFile::new_in(dir)?;
        let mut writer = BufWriter::new(json.as_file_mut());
        serde_json::to_writer(&mut writer, self)?;
        std::io::Write::flush(&mut writer)?;
        drop(writer);
        json.persist(json_path)?;
        png.persist(output)?;
        Ok(())
    }
}

fn output_dir(output: &Path) -> &Path {
    output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn png_file(dir: &Path, image: RgbImage) -> Result<NamedTempFile> {
    let mut file = NamedTempFile::new_in(dir)?;
    DynamicImage::ImageRgb8(image).write_to(file.as_file_mut(), ImageFormat::Png)?;
    Ok(file)
}

#[derive(Deserialize)]
struct SurfaceGrid {
    width: u32,
    height: u32,
    cells: Vec<Cell>,
}

impl SurfaceGrid {
    fn save(&self, land_cells: usize, output: &Path) -> Result<()> {
        let expected = u64::from(self.width) * u64::from(self.height);
        ensure!(
            expected > 0 && expected == self.cells.len() as u64,
            "prediction count does not match the grid dimensions"
        );
        ensure!(
            land_cells <= self.cells.len(),
            "land count exceeds the grid size"
        );
        let surfaces = self
            .cells
            .iter()
            .map(|cell| {
                cell.surface
                    .as_ref()
                    .context("expected Land and Ocean probabilities")
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            surfaces
                .iter()
                .all(|surface| (0.0..=1.0).contains(&surface.land_share)),
            "expected relative land probabilities between 0 and 1"
        );
        let mut order: Vec<_> = (0..surfaces.len()).collect();
        order.sort_by(|&a, &b| surfaces[b].land_share.total_cmp(&surfaces[a].land_share));
        let mut land = vec![false; surfaces.len()];
        for index in order.into_iter().take(land_cells) {
            land[index] = true;
        }
        let ranked = RgbImage::from_fn(self.width, self.height, |x, y| {
            Rgb(if land[(x + y * self.width) as usize] {
                LAND
            } else {
                OCEAN
            })
        });
        let probabilities = RgbImage::from_fn(self.width, self.height, |x, y| {
            Rgb(surfaces[(x + y * self.width) as usize].color(1.0))
        });
        let dir = output_dir(output);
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
        probabilities.persist(probability_path)?;
        ranked.persist(output)?;
        Ok(())
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.contrast.is_finite() && args.contrast > 0.0,
        "contrast must be positive and finite"
    );
    ensure!(args.levels.len() <= 24, "use at most 24 elevation cutoffs");
    ensure!(
        args.levels.windows(2).all(|p| p[0] < p[1]),
        "elevation cutoffs must be strictly increasing"
    );
    ensure!(
        args.output
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("png")),
        "output must end in .png"
    );
    if let Some(land_cells) = args.land_cells {
        let grid: SurfaceGrid = serde_json::from_reader(BufReader::new(File::open(&args.model)?))
            .context("reading saved land and ocean predictions")?;
        grid.save(land_cells, &args.output)?;
        return Ok(());
    }
    let checkpoint = (!args.openrouter)
        .then(|| model::resolve(&args.model, &args.revision))
        .transpose()?;
    let width = args.width;
    let height = args.height.unwrap_or(width / 2);
    let water = if args.water_label { "Water" } else { "Ocean" };
    let question = if args.cell_centers {
        POINT_PROMPT
    } else {
        SURFACE_PROMPT
    }
    .replace("{water}", water);
    let bands = if args.land_ocean {
        vec![
            Band {
                label: if args.water_label { 'W' } else { 'O' },
                name: water.into(),
                rgb: OCEAN,
            },
            Band {
                label: 'L',
                name: "Land".into(),
                rgb: LAND,
            },
        ]
    } else {
        bands(&args.levels)
    };
    let choices: Vec<Vec<String>> = bands
        .iter()
        .map(|band| {
            if args.land_ocean {
                let lower = band.name.to_ascii_lowercase();
                vec![
                    band.name.clone(),
                    format!(" {}", band.name),
                    format!(" {lower}"),
                    lower,
                ]
            } else {
                vec![format!(" {}", band.label)]
            }
        })
        .collect();
    let mut instructions = String::new();
    if !args.land_ocean {
        instructions.push_str("Choose the surface type and approximate land elevation above mean sea level for a point on Earth. Reply with just the answer letter.\n");
        for band in &bands {
            writeln!(&mut instructions, "{}. {}", band.label, band.name)?;
        }
    }
    let mut indices = scan_indices(width, height, args.column_first);
    let locations = indices.clone().map(|index| {
        if args.cell_centers {
            return point_question(&question, index, width, height);
        }
        if args.land_ocean {
            return surface_question(&question, index, width, height);
        }
        let (lat, lon) = coordinates(index, width, height);
        let ns = if lat < 0.0 { 'S' } else { 'N' };
        let ew = if lon < 0.0 { 'W' } else { 'E' };
        format!(
            "Latitude {:.4}° {ns}, longitude {:.4}° {ew}.",
            lat.abs(),
            lon.abs()
        )
    });
    let total = (width * height) as usize;
    let mut cells: Vec<_> = (0..total).map(|_| None).collect();
    let mut scored = 0;
    let backend = if args.openrouter {
        "OpenRouter"
    } else {
        &args.device
    };
    eprintln!("Scoring {width} × {height} cells on {backend}");
    let start = Instant::now();
    let mut on_cell = |index: u32, cell: Cell| -> Result<()> {
        cells[index as usize] = Some(cell);
        scored += 1;
        if scored % (width as usize * (height as usize / 10).max(1)) == 0 || scored == total {
            eprintln!(
                "{scored}/{total} cells ({:.1}s)",
                start.elapsed().as_secs_f64()
            );
        }
        Ok(())
    };
    let revision = if let Some((path, revision)) = checkpoint {
        let suffix = if args.land_ocean { "" } else { "Answer:" };
        model::score_grid(
            &path,
            &args.device,
            &choices,
            &instructions,
            locations,
            suffix,
            |scores, top| {
                ensure!(
                    scores.len() == bands.len(),
                    "model returned the wrong number of scores"
                );
                let index = indices.next().context("model returned too many cells")?;
                let cell = if args.land_ocean {
                    Cell::from_surface(scores[0].1, scores[1].1, top.context("missing top token")?)?
                } else {
                    Cell::from_scores(&scores.iter().map(|&(logit, _)| logit).collect::<Vec<_>>())?
                };
                on_cell(index, cell)
            },
        )?;
        revision
    } else {
        openrouter::score_grid(&args.model, &choices, indices.zip(locations), on_cell)?;
        None
    };
    let cells = cells
        .into_iter()
        .collect::<Option<_>>()
        .context("model left cells unscored")?;
    Map {
        model: &args.model,
        revision,
        width,
        height,
        column_first: args.column_first,
        color_contrast: args.contrast,
        levels_m: if args.land_ocean { &[] } else { &args.levels },
        bands,
        projection: if args.land_ocean && !args.cell_centers {
            "equirectangular, cell bounds, north to south then west to east"
        } else {
            "equirectangular, cell centers, north to south then west to east"
        },
        method: if args.openrouter {
            "first visible token from OpenRouter; sums include only case and space variants present in the returned alternatives"
        } else if args.land_ocean {
            "full-vocabulary probabilities multiplied along each case and space variant and summed over the variants; land_share is Land divided by the combined answer probability"
        } else {
            "highest next-token logit; share is softmax over the permitted labels"
        },
        prompt: if args.land_ocean {
            question
        } else {
            instructions + "Latitude {lat}, longitude {lon}."
        },
        cells,
    }
    .save(&args.output)?;
    println!("{}", args.output.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_the_same_north_up_grid_to_png_and_json() -> Result<()> {
        let coords: Vec<_> = scan_indices(3, 2, true)
            .map(|index| coordinates(index, 3, 2))
            .collect();
        assert_eq!(
            coords,
            [
                (45.0, -120.0),
                (-45.0, -120.0),
                (45.0, 0.0),
                (-45.0, 0.0),
                (45.0, 120.0),
                (-45.0, 120.0)
            ]
        );
        let levels = [250];
        let map = Map {
            model: "fixture",
            revision: None,
            width: 2,
            height: 2,
            column_first: true,
            color_contrast: 1.0,
            levels_m: &levels,
            bands: bands(&levels),
            projection: "equirectangular",
            method: "highest next-token logit",
            prompt: String::new(),
            cells: [
                [1000.0, 999.0, 998.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0],
            ]
            .iter()
            .map(|scores| Cell::from_scores(scores))
            .collect::<Result<_>>()?,
        };
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("map.png");
        map.save(&path)?;
        let png = image::open(&path)?.into_rgb8();
        assert_eq!(png.dimensions(), (2, 2));
        let data: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.with_extension("json"))?)?;
        for (index, band) in [0, 1, 2, 0].into_iter().enumerate() {
            assert_eq!(data["cells"][index]["band"], band);
            assert_eq!(
                png.get_pixel(index as u32 % 2, index as u32 / 2).0,
                map.bands[band].rgb
            );
        }
        let share = data["cells"][0]["share"]
            .as_f64()
            .context("missing score share")?;
        assert!((share - 0.665_241).abs() < 0.000_001);
        Ok(())
    }
}
#[test]
fn surface_questions_and_colors_follow_cell_bounds_and_relative_probability() -> Result<()> {
    assert_eq!(
        surface_question(&SURFACE_PROMPT.replace("{water}", "Ocean"), 368, 48, 24),
        "A grid cell on Earth spans latitudes 30° N to 37.5° N and longitudes 60° E to 67.5° E. If you had to choose, does ocean or land cover more of this cell? Reply with Ocean or Land."
    );
    assert_eq!(
        point_question(&POINT_PROMPT.replace("{water}", "Ocean"), 368, 48, 24),
        "At latitude 33.75 and longitude 63.75, is this point on land or in the ocean? Reply with Ocean or Land."
    );
    assert_eq!(
        point_question(&POINT_PROMPT.replace("{water}", "Water"), 368, 48, 24),
        "At latitude 33.75 and longitude 63.75, is this point on land or in the ocean? Reply with Water or Land."
    );
    let cell = Cell::from_surface(0.125, 0.375, ("Other".into(), 0.5))?;
    assert_eq!(cell.band, 1);
    let surface = cell.surface.context("missing likelihoods")?;
    assert_eq!(surface.ocean_probability, 0.125);
    assert_eq!(surface.land_probability, 0.375);
    assert!((surface.land_share - 0.75).abs() < 1e-10);
    assert_eq!(surface.color(1.0), [140, 183, 162]);
    assert_eq!(surface.color(2.0), LAND);
    assert_eq!(surface.land_share, 0.75);
    assert!(Cell::from_surface(0.0, 0.0, ("Other".into(), 1.0)).is_err());
    Ok(())
}
