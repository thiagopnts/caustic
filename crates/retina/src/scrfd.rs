//! Decoding SCRFD's outputs into faces, as InsightFace does.

/// A face a detector found: its box, its score, and its five landmarks, in
/// picture pixels. The landmarks are the left eye, right eye, nose tip, and
/// left and right mouth corners, as the picture shows them.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Face {
    /// Left, top, right, and bottom.
    pub bbox: [f32; 4],
    /// How sure the detector is, from 0 to 1.
    pub score: f32,
    /// The five landmarks.
    pub landmarks: [(f32, f32); 5],
}

impl Face {
    /// The box's area.
    pub fn area(&self) -> f32 {
        let [left, top, right, bottom] = self.bbox;
        (right - left).max(0.0) * (bottom - top).max(0.0)
    }

    /// The face scaled by `factor`, as from a detector's input back to the
    /// picture it was resized from.
    pub fn scaled(self, factor: f32) -> Self {
        Self {
            bbox: self.bbox.map(|value| value * factor),
            landmarks: self.landmarks.map(|(x, y)| (x * factor, y * factor)),
            ..self
        }
    }
}

/// How many anchors SCRFD's detectors place at each location.
const ANCHORS: usize = 2;

/// Decodes one stride's outputs, for an input `width` pixels wide, into the
/// faces scoring at least `threshold`, in input pixels.
///
/// `scores` has an entry an anchor, `boxes` four distances, and `points`
/// ten, all in units of the stride. Anchors sit at each `stride`-pixel
/// location, row by row, two at each.
pub fn decode(
    stride: u32,
    width: u32,
    scores: &[f32],
    boxes: &[f32],
    points: &[f32],
    threshold: f32,
    out: &mut Vec<Face>,
) {
    let columns = (width / stride.max(1)) as usize;
    let anchors = scores.len().min(boxes.len() / 4).min(points.len() / 10);
    let stride = stride as f32;
    for (anchor, score) in scores[..anchors].iter().enumerate() {
        if *score < threshold {
            continue;
        }
        let location = anchor / ANCHORS;
        let cx = (location % columns.max(1)) as f32 * stride;
        let cy = (location / columns.max(1)) as f32 * stride;
        let d = &boxes[anchor * 4..anchor * 4 + 4];
        let p = &points[anchor * 10..anchor * 10 + 10];
        out.push(Face {
            bbox: [
                cx - d[0] * stride,
                cy - d[1] * stride,
                cx + d[2] * stride,
                cy + d[3] * stride,
            ],
            score: *score,
            landmarks: std::array::from_fn(|i| {
                (cx + p[2 * i] * stride, cy + p[2 * i + 1] * stride)
            }),
        });
    }
}

/// Keeps the best face of each group overlapping by more than `iou`,
/// greedily, best first, as InsightFace does, its areas a pixel wider.
pub fn suppress(faces: &mut Vec<Face>, iou: f32) {
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    let area = |[left, top, right, bottom]: [f32; 4]| {
        (right - left + 1.0) * (bottom - top + 1.0)
    };
    let mut kept: Vec<Face> = Vec::with_capacity(faces.len());
    for face in faces.drain(..) {
        let overlaps = kept.iter().any(|best| {
            let width = (face.bbox[2].min(best.bbox[2]) - face.bbox[0].max(best.bbox[0])
                + 1.0)
                .max(0.0);
            let height =
                (face.bbox[3].min(best.bbox[3]) - face.bbox[1].max(best.bbox[1]) + 1.0)
                    .max(0.0);
            let shared = width * height;
            shared / (area(face.bbox) + area(best.bbox) - shared) > iou
        });
        if !overlaps {
            kept.push(face);
        }
    }
    *faces = kept;
}
