use std::f64::consts::{FRAC_PI_3, PI};

pub const NAME: &str = "Equal Earth (spherical), cell centers, north to south then west to east";

const M: f64 = 0.866_025_403_784_438_6;
const A1: f64 = 1.340264;
const A2: f64 = -0.081106;
const A3: f64 = 0.000893;
const A4: f64 = 0.003796;

fn northing(theta: f64) -> (f64, f64) {
    let squared = theta * theta;
    let sixth = squared * squared * squared;
    (
        theta * (A1 + A2 * squared + (A3 + A4 * squared) * sixth),
        A1 + 3.0 * A2 * squared + (7.0 * A3 + 9.0 * A4 * squared) * sixth,
    )
}

pub fn cell_centers(width: u32, height: u32) -> Vec<Option<[f64; 2]>> {
    let x_max = PI / (M * A1);
    let y_max = northing(FRAC_PI_3).0;
    let mut centers = Vec::with_capacity((width * height) as usize);
    for row in 0..height {
        let y = (1.0 - 2.0 * (f64::from(row) + 0.5) / f64::from(height)) * y_max;
        let mut theta = y;
        for _ in 0..6 {
            let (value, derivative) = northing(theta);
            theta -= (value - y) / derivative;
        }
        let lat = (theta.sin() / M).clamp(-1.0, 1.0).asin().to_degrees();
        let longitude_scale = M * northing(theta).1 / theta.cos();
        for col in 0..width {
            let x = (2.0 * (f64::from(col) + 0.5) / f64::from(width) - 1.0) * x_max;
            let lon = (x * longitude_scale).to_degrees();
            centers.push((lon.abs() <= 180.0).then_some([lat, lon]));
        }
    }
    centers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_proj_for_the_world_grid() {
        let centers = cell_centers(120, 60);
        assert_eq!(centers.len(), 7200);
        assert_eq!(centers.iter().flatten().count(), 6348);
        assert!(centers[0].is_none() && centers[7199].is_none());
        for (index, expected) in [
            (24, [81.34597179973767, -174.26248313163802]),
            (3600, [-1.0838503181115506, -178.51525707283287]),
            (7140, [-81.34597179973767, 2.454401170868133]),
        ] {
            let [lat, lon] = centers[index].unwrap();
            assert!((lat - expected[0]).abs() < 1e-8);
            assert!((lon - expected[1]).abs() < 1e-8);
        }
    }
}
