//! Faces followed from picture to picture: each face a detector finds takes
//! the track of the face whose box it overlaps most in the pictures before,
//! so that a person keeps one track through a video, and a stage can work on
//! each person in turn.

use crate::scrfd::Face;

/// One person's faces through a video: a number no other track of its
/// tracker has.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct Track(pub u32);

/// Follows faces through a video's pictures, by how much each face's box
/// overlaps each track's last.
#[derive(Clone, Debug)]
pub struct Tracker {
    open: Vec<Open>,
    next: u32,
    overlap: f32,
    patience: usize,
}

/// A track still open: its last box, and the pictures since its face was
/// last seen.
#[derive(Clone, Debug)]
struct Open {
    track: Track,
    bbox: [f32; 4],
    missing: usize,
}

impl Default for Tracker {
    /// Tracks a face from picture to picture while its boxes overlap by a
    /// third of their union, and through half a second of pictures at 60
    /// frames a second without it, such as when it turns away or another
    /// passes in front.
    fn default() -> Self {
        Self::new(1.0 / 3.0, 30)
    }
}

impl Tracker {
    /// A tracker that gives a face a track whose last box overlaps its own by
    /// at least `overlap` of their union, and closes a track once
    /// `patience` pictures have passed without its face.
    pub fn new(overlap: f32, patience: usize) -> Self {
        Self {
            open: Vec::new(),
            next: 0,
            overlap,
            patience,
        }
    }

    /// The track of each of `faces`, found in the next picture, in their
    /// order: the open track whose last box it overlaps most, the best
    /// overlaps paired first, or a new track.
    pub fn follow(&mut self, faces: &[Face]) -> Vec<Track> {
        let mut pairs: Vec<(f32, usize, usize)> = faces
            .iter()
            .enumerate()
            .flat_map(|(face, found)| {
                self.open.iter().enumerate().map(move |(open, track)| {
                    (overlap(found.bbox, track.bbox), face, open)
                })
            })
            .filter(|(overlap, ..)| *overlap >= self.overlap)
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut tracks: Vec<Option<Track>> = vec![None; faces.len()];
        let mut taken = vec![false; self.open.len()];
        for (_, face, open) in pairs {
            if tracks[face].is_none() && !taken[open] {
                tracks[face] = Some(self.open[open].track);
                taken[open] = true;
                self.open[open].bbox = faces[face].bbox;
                self.open[open].missing = 0;
            }
        }
        for (open, taken) in self.open.iter_mut().zip(&taken) {
            if !taken {
                open.missing += 1;
            }
        }
        let patience = self.patience;
        self.open.retain(|open| open.missing <= patience);
        tracks
            .into_iter()
            .zip(faces)
            .map(|(track, face)| {
                track.unwrap_or_else(|| {
                    let track = Track(self.next);
                    self.next += 1;
                    self.open.push(Open {
                        track,
                        bbox: face.bbox,
                        missing: 0,
                    });
                    track
                })
            })
            .collect()
    }
}

/// How much two boxes overlap, as a share of their union.
fn overlap(a: [f32; 4], b: [f32; 4]) -> f32 {
    let width = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let height = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let shared = width * height;
    let area = |[left, top, right, bottom]: [f32; 4]| (right - left) * (bottom - top);
    let union = area(a) + area(b) - shared;
    if union > 0.0 { shared / union } else { 0.0 }
}
