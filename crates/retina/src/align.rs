//! Face alignment: the similarity that takes a face's five landmarks to
//! where a model's crops put them.

use lens_cuda::ops::Affine;

/// Where ArcFace's 112×112 crops put a face's eyes, nose tip, and mouth
/// corners, in the order face detectors give them: left eye, right eye,
/// nose, left and right mouth corners, as the picture shows them.
pub const ARCFACE: [(f64, f64); 5] = [
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
];

/// Where facexlib aligns a face's five landmarks in the 512×512 crops of
/// FFHQ's faces that GFPGAN takes, in the same order as [`ARCFACE`].
pub const FFHQ: [(f64, f64); 5] = [
    (192.98138, 239.94708),
    (318.90277, 240.1936),
    (256.63416, 314.01935),
    (201.26117, 371.41043),
    (313.08905, 371.15118),
];

/// Where [`FFHQ`] puts the landmarks in a crop `size` pixels a side.
pub fn ffhq(size: u32) -> [(f64, f64); 5] {
    let ratio = f64::from(size) / 512.0;
    FFHQ.map(|(x, y)| (x * ratio, y * ratio))
}

/// Where InsightFace aligns those landmarks in a crop `size` pixels a side:
/// the template scaled by `size / 112`, or, for a multiple of 128 such as
/// inswapper's, by `size / 128` and moved 8 pixels a 128 to the right.
pub fn template(size: u32) -> [(f64, f64); 5] {
    let size = f64::from(size);
    let (ratio, shift) = if size % 112.0 == 0.0 {
        (size / 112.0, 0.0)
    } else {
        (size / 128.0, 8.0 * size / 128.0)
    };
    ARCFACE.map(|(x, y)| (x * ratio + shift, y * ratio))
}

/// The similarity, a rotation, uniform scale, and translation, that takes
/// `from` closest to `to`, in least squares: what scikit-image's
/// `SimilarityTransform.estimate` finds for points not mirrored.
///
/// `None` when the points coincide, so no scale is found.
pub fn similarity(from: &[(f64, f64)], to: &[(f64, f64)]) -> Option<Affine> {
    let n = from.len().min(to.len());
    if n < 2 {
        return None;
    }
    let mean = |points: &[(f64, f64)]| {
        let (x, y) = points[..n]
            .iter()
            .fold((0.0, 0.0), |(x, y), point| (x + point.0, y + point.1));
        (x / n as f64, y / n as f64)
    };
    let (from_mean, to_mean) = (mean(from), mean(to));
    // For x̃ and ỹ, the points about their means, minimizes
    // Σ |[a −b; b a]·x̃ − ỹ|² over a and b.
    let (mut dot, mut cross, mut norm) = (0.0, 0.0, 0.0);
    for (from, to) in from[..n].iter().zip(&to[..n]) {
        let (x, y) = (from.0 - from_mean.0, from.1 - from_mean.1);
        let (u, v) = (to.0 - to_mean.0, to.1 - to_mean.1);
        dot += x * u + y * v;
        cross += x * v - y * u;
        norm += x * x + y * y;
    }
    if norm <= f64::EPSILON {
        return None;
    }
    let (a, b) = (dot / norm, cross / norm);
    let tx = to_mean.0 - (a * from_mean.0 - b * from_mean.1);
    let ty = to_mean.1 - (b * from_mean.0 + a * from_mean.1);
    Some(Affine([a, -b, tx, b, a, ty]))
}

/// How many picture pixels a crop's pixel spans, and how far the crop is
/// turned, for a similarity from picture to crop.
pub fn scale_and_angle(similarity: &Affine) -> (f64, f64) {
    let [a, _, _, b, _, _] = similarity.0;
    (1.0 / a.hypot(b), b.atan2(a))
}
