//! The masks faces paste back through, for
//! [`blend`](lens_cuda::ops::blend): InsightFace's for inswapper's faces, and
//! FaceFusion's soft box for the others; and the outlines of faces, for
//! masks drawn on the CPU, such as a video model's or the alpha
//! [`composite`](lens_cuda::ops::composite) takes.

use lens_cuda::ops::Mask;

/// InsightFace's paste mask for a square face crop `side` pixels across,
/// whose pixels each span `scale` picture pixels and which is turned by
/// `angle`, in crop pixels.
///
/// InsightFace warps a white square into the picture, erodes it with a
/// k × k kernel, k = max(extent / 10, 10), and blurs it with a Gaussian
/// kernel 2·max(extent / 20, 5) + 1 wide, at the sigma OpenCV picks for that
/// width; the extent is the square's span in the picture. Eroding a turned
/// square with an upright kernel insets each edge by (k − 1)/2 along both
/// axes' share of it, less the edge the warp's bilinear sampling adds, which
/// counts a pixel in at 20 of 255. What remains is under a pixel: an even
/// kernel erodes one side a pixel more than the other.
pub fn paste_mask(side: u32, scale: f64, angle: f64) -> Mask {
    let spread = angle.cos().abs() + angle.sin().abs();
    let extent = (f64::from(side) * scale * spread) as i64;
    let erode = (extent / 10).max(10) as f64;
    let width = (2 * (extent / 20).max(5) + 1) as f64;
    let sigma = 0.3 * ((width - 1.0) * 0.5 - 1.0) + 0.8;
    // A warped white pixel counts at 20 of 255: from 0.42 of a crop pixel
    // past the square's edge.
    let counted = 1.0 - 20.0 / 255.0 - 0.5;
    Mask {
        inset: ((erode - 1.0) / 2.0 * spread / scale - counted) as f32,
        sigma: (sigma / scale) as f32,
    }
}

/// The soft box FaceFusion pastes faces back through, for a square crop
/// `side` pixels across, at its default blur of 0.3: what restored faces,
/// and AlphaFace's swapped ones, paste back through.
///
/// That blur is 15% of the side, 76 pixels at GFPGAN's 512. The box leaves
/// out a border of half of it, 38 pixels, and its edge is blurred by a
/// Gaussian of a quarter, 19, all in the crop's pixels, wherever the face
/// is in the picture.
pub fn box_mask(side: u32) -> Mask {
    let blur = (f64::from(side) * 0.15).floor();
    Mask {
        inset: (blur / 2.0).floor().max(1.0) as f32,
        sigma: (blur / 4.0) as f32,
    }
}

/// The convex hull of `points`, by Andrew's monotone chain: the corners of
/// the smallest convex polygon that holds them all, in order around it.
/// Fewer than three distinct points are their own hull.
pub fn hull(points: &[(f32, f32)]) -> Vec<(f32, f32)> {
    let mut sorted: Vec<(f32, f32)> = points
        .iter()
        .copied()
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    sorted.dedup();
    if sorted.len() < 3 {
        return sorted;
    }
    let turn = |o: (f32, f32), a: (f32, f32), b: (f32, f32)| {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    let mut hull: Vec<(f32, f32)> = Vec::with_capacity(2 * sorted.len());
    for pass in [false, true] {
        let start = hull.len();
        let points: Box<dyn Iterator<Item = &(f32, f32)>> = if pass {
            Box::new(sorted.iter().rev())
        } else {
            Box::new(sorted.iter())
        };
        for &point in points {
            while hull.len() >= start + 2
                && turn(hull[hull.len() - 2], hull[hull.len() - 1], point) <= 0.0
            {
                hull.pop();
            }
            hull.push(point);
        }
        // Each chain's last point starts the other.
        hull.pop();
    }
    hull
}

/// The convex `polygon` grown by `radius` along each axis: what dilating it
/// with a square kernel `2 radius + 1` pixels wide gives, as OpenCV's
/// `dilate` does with one, which for a convex shape is the hull of its
/// corners moved to each of the square's.
pub fn grow(polygon: &[(f32, f32)], radius: f32) -> Vec<(f32, f32)> {
    let moved: Vec<(f32, f32)> = polygon
        .iter()
        .flat_map(|&(x, y)| {
            [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
                .map(|(dx, dy)| (x + dx * radius, y + dy * radius))
        })
        .collect();
    hull(&moved)
}

/// How much of each pixel of a `width` by `height` plane, row by row, the
/// convex `polygon` covers, from 0 to 1: 1 more than half of `feather`
/// pixels inside its edge, 0 as far outside, ramping between. A feather of a
/// pixel draws the polygon antialiased.
pub fn coverage(
    polygon: &[(f32, f32)],
    (width, height): (usize, usize),
    feather: f32,
) -> Vec<f32> {
    let mut plane = vec![0.0_f32; width * height];
    if polygon.len() < 3 || width == 0 || height == 0 {
        return plane;
    }
    let feather = feather.max(f32::EPSILON);
    // Each edge's outward unit normal, and its offset, whichever way round
    // the polygon goes.
    let area: f32 = polygon
        .iter()
        .zip(polygon.iter().cycle().skip(1))
        .map(|(a, b)| a.0 * b.1 - b.0 * a.1)
        .sum();
    let sign = if area >= 0.0 { 1.0 } else { -1.0 };
    let edges: Vec<(f32, f32, f32)> = polygon
        .iter()
        .zip(polygon.iter().cycle().skip(1))
        .filter_map(|(a, b)| {
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let length = dx.hypot(dy);
            (length > 0.0).then(|| {
                let (nx, ny) = (sign * dy / length, -sign * dx / length);
                (nx, ny, nx * a.0 + ny * a.1)
            })
        })
        .collect();
    let reach = feather / 2.0;
    let bound = |axis: fn(&(f32, f32)) -> f32, low: bool, limit: usize| {
        let values = polygon.iter().map(axis);
        let edge = if low {
            values.fold(f32::INFINITY, f32::min) - reach - 1.0
        } else {
            values.fold(f32::NEG_INFINITY, f32::max) + reach + 1.0
        };
        edge.clamp(0.0, limit as f32) as usize
    };
    let (x_start, x_end) = (bound(|p| p.0, true, width), bound(|p| p.0, false, width));
    let (y_start, y_end) = (bound(|p| p.1, true, height), bound(|p| p.1, false, height));
    for y in y_start..y_end {
        let row = &mut plane[y * width..(y + 1) * width];
        for (x, value) in row.iter_mut().enumerate().take(x_end).skip(x_start) {
            let (px, py) = (x as f32, y as f32);
            let distance = edges
                .iter()
                .map(|(nx, ny, offset)| nx * px + ny * py - offset)
                .fold(f32::NEG_INFINITY, f32::max);
            *value = (0.5 - distance / feather).clamp(0.0, 1.0);
        }
    }
    plane
}
