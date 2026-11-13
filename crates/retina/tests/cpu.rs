//! What retina does on the CPU: aligning faces, decoding detections,
//! reading ONNX tensors, rewriting models in mixed precision, and the masks
//! faces paste back through, against InsightFace's and FaceFusion's own.

use std::f64::consts::FRAC_1_SQRT_2;

use lens_cuda::ops::Affine;
use retina::align::{ARCFACE, FFHQ, ffhq, scale_and_angle, similarity, template};
use retina::mask::{box_mask, coverage, grow, hull, paste_mask};
use retina::onnx::last_initializer;
use retina::precision;
use retina::scrfd::{Face, decode, suppress};
use retina::track::{Track, Tracker};

fn close(a: (f64, f64), b: (f64, f64)) -> bool {
    (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9
}

#[test]
fn a_similarity_comes_back_from_the_points_it_moved() {
    // A face 2.3 times the template's size, turned 0.4 rad, at (100, 50).
    let (c, s) = (0.4_f64.cos() * 2.3, 0.4_f64.sin() * 2.3);
    let placed = Affine([c, -s, 100.0, s, c, 50.0]);
    let landmarks = ARCFACE.map(|point| placed.apply(point));
    let found = similarity(&landmarks, &ARCFACE).expect("a similarity");
    for (landmark, point) in landmarks.iter().zip(ARCFACE) {
        assert!(close(found.apply(*landmark), point), "{found:?}");
    }
    let (scale, angle) = scale_and_angle(&found);
    assert!((scale - 2.3).abs() < 1e-9 && (angle + 0.4).abs() < 1e-9);
    assert!(similarity(&[(1.0, 1.0); 5], &ARCFACE).is_none(), "no scale");
}

#[test]
fn templates_are_insightfaces() {
    assert_eq!(template(112), ARCFACE);
    for (point, arcface) in template(128).iter().zip(ARCFACE) {
        assert!(close(*point, (arcface.0 + 8.0, arcface.1)));
    }
    for (point, arcface) in template(224).iter().zip(ARCFACE) {
        assert!(close(*point, (arcface.0 * 2.0, arcface.1 * 2.0)));
    }
}

#[test]
fn ffhqs_template_is_upright_and_scales_with_its_crop() {
    assert_eq!(ffhq(512), FFHQ);
    for (point, ffhq) in ffhq(1024).iter().zip(FFHQ) {
        assert!(close(*point, (ffhq.0 * 2.0, ffhq.1 * 2.0)));
    }
    // FFHQ's faces are upright: eyes level, the nose between them, and the
    // mouth's corners level, as far apart as the eyes nearly.
    let [left_eye, right_eye, nose, left_mouth, right_mouth] = FFHQ;
    assert!((left_eye.1 - right_eye.1).abs() < 0.5);
    assert!(((left_eye.0 + right_eye.0) / 2.0 - nose.0).abs() < 1.0);
    assert!((left_mouth.1 - right_mouth.1).abs() < 0.5);
    let (eyes, mouth) = (right_eye.0 - left_eye.0, right_mouth.0 - left_mouth.0);
    assert!(mouth < eyes && mouth > 0.8 * eyes, "{eyes} {mouth}");
}

#[test]
fn detections_decode_at_their_anchors() {
    // Stride 8 over a 32-pixel input: 4 locations a row, 2 anchors each.
    let anchors = 4 * 4 * 2;
    let mut scores = vec![0.1_f32; anchors];
    let mut boxes = vec![0.0_f32; anchors * 4];
    let mut points = vec![0.0_f32; anchors * 10];
    // The second anchor at the second row's third location: (16, 8).
    let anchor = (4 + 2) * 2 + 1;
    scores[anchor] = 0.9;
    boxes[anchor * 4..anchor * 4 + 4].copy_from_slice(&[1.0, 1.0, 2.0, 2.0]);
    for (i, point) in points[anchor * 10..anchor * 10 + 10].iter_mut().enumerate() {
        *point = i as f32 * 0.25;
    }
    let mut faces = Vec::new();
    decode(8, 32, &scores, &boxes, &points, 0.5, &mut faces);
    assert_eq!(faces.len(), 1);
    let face = faces[0];
    assert_eq!(face.bbox, [8.0, 0.0, 32.0, 24.0]);
    assert_eq!(face.score, 0.9);
    assert_eq!(face.landmarks[0], (16.0, 10.0));
    assert_eq!(face.landmarks[4], (32.0, 26.0));
}

#[test]
fn overlapping_faces_keep_the_best() {
    let face = |bbox: [f32; 4], score: f32| Face {
        bbox,
        score,
        landmarks: [(0.0, 0.0); 5],
    };
    let mut faces = vec![
        face([1.0, 1.0, 11.0, 11.0], 0.8),
        face([50.0, 50.0, 60.0, 60.0], 0.7),
        face([0.0, 0.0, 10.0, 10.0], 0.9),
    ];
    suppress(&mut faces, 0.4);
    let scores: Vec<f32> = faces.iter().map(|face| face.score).collect();
    assert_eq!(scores, [0.9, 0.7]);
}

/// Protocol Buffers by hand: a varint, and fields of each wire type.
fn varint(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

fn field(number: u64, wire: u64, out: &mut Vec<u8>) {
    varint(number << 3 | wire, out);
}

fn bytes(number: u64, payload: &[u8], out: &mut Vec<u8>) {
    field(number, 2, out);
    varint(payload.len() as u64, out);
    out.extend_from_slice(payload);
}

/// A `TensorProto` of floats: raw, or as `float_data`.
fn tensor(
    name: &str,
    dims: &[u64],
    values: &[f32],
    raw: bool,
    external: bool,
) -> Vec<u8> {
    let mut out = Vec::new();
    for dim in dims {
        field(1, 0, &mut out);
        varint(*dim, &mut out);
    }
    field(2, 0, &mut out);
    varint(1, &mut out);
    bytes(8, name.as_bytes(), &mut out);
    let data: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    bytes(if raw { 9 } else { 4 }, &data, &mut out);
    if external {
        field(14, 0, &mut out);
        varint(1, &mut out);
    }
    out
}

/// A model of a node and the given initializers, written to a file.
fn model(name: &str, initializers: &[Vec<u8>]) -> std::path::PathBuf {
    let mut graph = Vec::new();
    bytes(1, b"a node, which the reader skips", &mut graph);
    for initializer in initializers {
        bytes(5, initializer, &mut graph);
    }
    bytes(2, b"graph", &mut graph);
    let mut model = Vec::new();
    field(1, 0, &mut model);
    varint(9, &mut model);
    bytes(2, b"retina", &mut model);
    bytes(7, &graph, &mut model);
    field(8, 1, &mut model);
    model.extend_from_slice(&[0; 8]);
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::write(&path, model).expect("write the model");
    path
}

#[test]
fn the_last_initializer_is_read_from_the_file() {
    let first = tensor("weights", &[2, 2], &[1.0, 2.0, 3.0, 4.0], true, false);
    for raw in [true, false] {
        let emap = tensor(
            "emap",
            &[2, 3],
            &[0.5, -1.5, 2.0, 0.0, 7.25, -3.0],
            raw,
            false,
        );
        let path = model(&format!("model-{raw}.onnx"), &[first.clone(), emap]);
        let last = last_initializer(&path).expect("an initializer");
        assert_eq!(last.name, "emap");
        assert_eq!(last.dims, [2, 3]);
        assert_eq!(last.data, [0.5, -1.5, 2.0, 0.0, 7.25, -3.0]);
    }
    let path = model("bare.onnx", &[]);
    assert!(last_initializer(&path).is_err(), "no initializers");
    let outside = tensor("emap", &[1], &[0.0], true, true);
    let path = model("outside.onnx", &[outside]);
    assert!(last_initializer(&path).is_err(), "external data");
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("missing.onnx");
    assert!(last_initializer(&path).is_err(), "no file");
}

/// InsightFace's paste mask, as it makes it: a white square warped into the
/// picture, thresholded, eroded, blurred, as OpenCV does each.
fn insightface_mask(
    side: usize,
    to_picture: &Affine,
    width: usize,
    height: usize,
) -> Vec<f64> {
    let to_crop = to_picture.invert().expect("invertible");
    // The white square, warped bilinearly, black outside, then above 20 of
    // 255 counted in.
    let mut white = vec![0.0; width * height];
    for y in 0..height {
        for x in 0..width {
            let (u, v) = to_crop.apply((x as f64, y as f64));
            let (x0, y0) = (u.floor(), v.floor());
            let (ax, ay) = (u - x0, v - y0);
            let mut sum = 0.0;
            for (dy, wy) in [(0.0, 1.0 - ay), (1.0, ay)] {
                for (dx, wx) in [(0.0, 1.0 - ax), (1.0, ax)] {
                    let (px, py) = (x0 + dx, y0 + dy);
                    if px >= 0.0 && py >= 0.0 && px < side as f64 && py < side as f64 {
                        sum += wx * wy * 255.0;
                    }
                }
            }
            white[y * width + x] = if sum > 20.0 { 255.0 } else { 0.0 };
        }
    }
    let (rows, columns): (Vec<usize>, Vec<usize>) = (0..width * height)
        .filter(|at| white[*at] == 255.0)
        .map(|at| (at / width, at % width))
        .unzip();
    let span =
        |values: &[usize]| values.iter().max().unwrap() - values.iter().min().unwrap();
    let extent = ((span(&rows) * span(&columns)) as f64).sqrt() as usize;
    // Eroded with a k × k kernel anchored at its center: by rows, then by
    // columns, which is the same for a square kernel.
    let k = (extent / 10).max(10);
    let anchor = k / 2;
    let erode = |image: &[f64], along_rows: bool| -> Vec<f64> {
        let mut out = vec![0.0; width * height];
        for y in 0..height {
            for x in 0..width {
                let inside = (0..k).all(|i| {
                    let (px, py) = if along_rows {
                        (x + i, y + anchor)
                    } else {
                        (x + anchor, y + i)
                    };
                    px >= anchor
                        && py >= anchor
                        && px - anchor < width
                        && py - anchor < height
                        && image[(py - anchor) * width + px - anchor] == 255.0
                });
                out[y * width + x] = if inside { 255.0 } else { 0.0 };
            }
        }
        out
    };
    let eroded = erode(&erode(&white, true), false);
    // Blurred by OpenCV's Gaussian for a kernel `size` wide, by rows then
    // columns, its border reflected.
    let size = 2 * (extent / 20).max(5) + 1;
    let sigma = 0.3 * ((size as f64 - 1.0) * 0.5 - 1.0) + 0.8;
    let weights: Vec<f64> = (0..size)
        .map(|i| {
            (-((i as f64 - (size / 2) as f64).powi(2)) / (2.0 * sigma * sigma)).exp()
        })
        .collect();
    let total: f64 = weights.iter().sum();
    let reflect = |i: i64, n: usize| -> usize {
        let n = n as i64;
        let i = if i < 0 {
            -i
        } else if i >= n {
            2 * n - 2 - i
        } else {
            i
        };
        i as usize
    };
    let blur = |image: &[f64], along_rows: bool| -> Vec<f64> {
        let mut out = vec![0.0; width * height];
        for y in 0..height {
            for x in 0..width {
                let mut sum = 0.0;
                for (i, weight) in weights.iter().enumerate() {
                    let offset = i as i64 - (size / 2) as i64;
                    let (px, py) = if along_rows {
                        (reflect(x as i64 + offset, width), y)
                    } else {
                        (x, reflect(y as i64 + offset, height))
                    };
                    sum += weight * image[py * width + px];
                }
                out[y * width + x] = sum / total;
            }
        }
        out
    };
    let blurred = blur(&blur(&eroded, true), false);
    blurred.into_iter().map(|value| value / 255.0).collect()
}

#[test]
fn the_paste_mask_is_insightfaces_in_closed_form() {
    // A frame large enough for every face's square, as InsightFace sizes its
    // erosion and blur by the square's whole extent.
    let (side, width, height) = (128, 600, 600);
    for (scale, angle) in [(1.6_f64, 0.0_f64), (1.6, 0.35), (0.7, -0.2), (2.4, 0.6)] {
        let (c, s) = (angle.cos() * scale, angle.sin() * scale);
        let center = (side as f64 - 1.0) / 2.0;
        let to_picture = Affine([
            c,
            -s,
            300.0 - c * center + s * center,
            s,
            c,
            300.0 - s * center - c * center,
        ]);
        let theirs = insightface_mask(side, &to_picture, width, height);
        let mask = paste_mask(side as u32, scale, angle);
        let to_crop = to_picture.invert().expect("invertible");
        let (low, high) = (
            f64::from(mask.inset) - 0.5,
            side as f64 - 0.5 - f64::from(mask.inset),
        );
        let k = FRAC_1_SQRT_2 / f64::from(mask.sigma);
        let cover = |t: f64| 0.5 * (erf((t - low) * k) - erf((t - high) * k));
        let mut total = 0.0;
        let mut furthest = 0.0_f64;
        for y in 0..height {
            for x in 0..width {
                let (u, v) = to_crop.apply((x as f64, y as f64));
                let ours = cover(u) * cover(v);
                let off = (ours - theirs[y * width + x]).abs();
                total += off;
                furthest = furthest.max(off);
            }
        }
        let mean = total / (width * height) as f64;
        assert!(
            mean < 0.002 && furthest < 0.16,
            "scale {scale}, angle {angle}: {mean:.4} off on average, {furthest:.3} at most"
        );
    }
}

/// FaceFusion's box for a crop `side` pixels across, along one axis, as it
/// makes it: ones but for a border of half its blur, blurred by OpenCV's
/// Gaussian of a quarter of it, the kernel's size picked by OpenCV for a
/// float image, its border reflected. The box is this line times itself.
fn facefusion_box(side: usize) -> Vec<f64> {
    // `int(crop * 0.5 * face_mask_blur)`, at its default blur of 0.3.
    let blur = (side as f64 * 0.5 * 0.3) as usize;
    let border = (blur / 2).max(1);
    let line: Vec<f64> = (0..side)
        .map(|i| f64::from(u8::from(i >= border && i < side - border)))
        .collect();
    let sigma = blur as f64 * 0.25;
    let size = (sigma * 8.0 + 1.0).round() as usize | 1;
    let half = (size / 2) as i64;
    let weights: Vec<f64> = (0..size as i64)
        .map(|i| (-((i - half) as f64).powi(2) / (2.0 * sigma * sigma)).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let reflect = |i: i64| -> usize {
        let n = side as i64;
        (if i < 0 {
            -i
        } else if i >= n {
            2 * n - 2 - i
        } else {
            i
        }) as usize
    };
    (0..side as i64)
        .map(|x| {
            let sum: f64 = (0..size as i64)
                .map(|i| weights[i as usize] * line[reflect(x + i - half)])
                .sum();
            sum / total
        })
        .collect()
}

#[test]
fn the_box_mask_is_facefusions_in_closed_form() {
    let gfpgan = box_mask(512);
    assert_eq!(
        (gfpgan.inset, gfpgan.sigma),
        (38.0, 19.0),
        "at GFPGAN's 512"
    );
    for side in [256, 512, 1024] {
        let mask = box_mask(side as u32);
        let (low, high) = (
            f64::from(mask.inset) - 0.5,
            side as f64 - 0.5 - f64::from(mask.inset),
        );
        let k = FRAC_1_SQRT_2 / f64::from(mask.sigma);
        let cover = |t: f64| 0.5 * (erf((t - low) * k) - erf((t - high) * k));
        let theirs = facefusion_box(side);
        let offs: Vec<f64> = theirs
            .iter()
            .enumerate()
            .map(|(x, theirs)| (cover(x as f64) - theirs).abs())
            .collect();
        let mean = offs.iter().sum::<f64>() / side as f64;
        let furthest = offs.iter().copied().fold(0.0, f64::max);
        // Most at the crop's very edge, where OpenCV reflects the box back
        // in and the mask is under a twentieth.
        assert!(
            mean < 0.001 && furthest < 0.03,
            "side {side}: {mean:.5} off on average, {furthest:.4} at most"
        );
    }
}

/// The error function, to about 1e-7 (Abramowitz and Stegun 7.1.26).
fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    (1.0 - poly * (-x * x).exp()).copysign(x)
}

/// A `NodeProto`: `op` from `inputs` to `outputs`, with `attributes`.
fn node(op: &str, inputs: &[&str], outputs: &[&str], attributes: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for input in inputs {
        bytes(1, input.as_bytes(), &mut out);
    }
    for output in outputs {
        bytes(2, output.as_bytes(), &mut out);
    }
    bytes(4, op.as_bytes(), &mut out);
    for attribute in attributes {
        bytes(5, attribute, &mut out);
    }
    out
}

/// A `ValueInfoProto` that names a tensor, and nothing more.
fn value_info(name: &str) -> Vec<u8> {
    let mut out = Vec::new();
    bytes(1, name.as_bytes(), &mut out);
    out
}

/// A `ModelProto` of one graph: `nodes`, then `initializers`, the input `X`,
/// `outputs`, and value infos for `infos`.
fn graph_model(
    nodes: &[Vec<u8>],
    initializers: &[Vec<u8>],
    outputs: &[&str],
    infos: &[&str],
) -> Vec<u8> {
    let mut graph = Vec::new();
    for node in nodes {
        bytes(1, node, &mut graph);
    }
    bytes(2, b"graph", &mut graph);
    for initializer in initializers {
        bytes(5, initializer, &mut graph);
    }
    bytes(11, &value_info("X"), &mut graph);
    for output in outputs {
        bytes(12, &value_info(output), &mut graph);
    }
    for info in infos {
        bytes(13, &value_info(info), &mut graph);
    }
    let mut model = Vec::new();
    field(1, 0, &mut model);
    varint(9, &mut model);
    bytes(7, &graph, &mut model);
    model
}

/// A field's value: a varint, or the bytes after a length.
enum Value {
    Varint(u64),
    Bytes(Vec<u8>),
}

/// A message's fields, in order, by number.
fn message_fields(message: &[u8]) -> Vec<(u64, Value)> {
    let read = |at: &mut usize| {
        let mut value = 0_u64;
        for shift in (0..64).step_by(7) {
            let byte = message[*at];
            *at += 1;
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                break;
            }
        }
        value
    };
    let (mut at, mut fields) = (0, Vec::new());
    while at < message.len() {
        let key = read(&mut at);
        let value = match key & 7 {
            0 => Value::Varint(read(&mut at)),
            2 => {
                let length = read(&mut at) as usize;
                at += length;
                Value::Bytes(message[at - length..at].to_vec())
            }
            wire => panic!("wire type {wire}"),
        };
        fields.push((key >> 3, value));
    }
    fields
}

/// A node as the tests compare them: its op, inputs, and outputs, and the
/// type a `Cast` casts to.
type Node = (String, Vec<String>, Vec<String>, Option<u64>);

/// A model's nodes, and the names of its value infos.
fn graph_of(model: &[u8]) -> (Vec<Node>, Vec<String>) {
    let text = |bytes: &[u8]| String::from_utf8(bytes.to_vec()).expect("UTF-8");
    let (mut nodes, mut infos) = (Vec::new(), Vec::new());
    for (number, value) in message_fields(model) {
        let (7, Value::Bytes(graph)) = (number, value) else {
            continue;
        };
        for (number, value) in message_fields(&graph) {
            let Value::Bytes(message) = value else {
                continue;
            };
            match number {
                1 => {
                    let mut node: Node = (String::new(), Vec::new(), Vec::new(), None);
                    for (number, value) in message_fields(&message) {
                        let Value::Bytes(value) = value else { continue };
                        match number {
                            1 => node.1.push(text(&value)),
                            2 => node.2.push(text(&value)),
                            4 => node.0 = text(&value),
                            5 => {
                                for (number, value) in message_fields(&value) {
                                    if let (3, Value::Varint(to)) = (number, value) {
                                        node.3 = Some(to);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    nodes.push(node);
                }
                13 => {
                    for (number, value) in message_fields(&message) {
                        if let (1, Value::Bytes(name)) = (number, value) {
                            infos.push(text(&name));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    (nodes, infos)
}

fn expect(op: &str, inputs: &[&str], outputs: &[&str], to: Option<u64>) -> Node {
    let owned = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect();
    (op.to_owned(), owned(inputs), owned(outputs), to)
}

#[test]
fn mixed_precision_casts_around_convolutions_and_matrix_products() {
    let model = graph_model(
        &[
            node("Conv", &["X", "W", "B"], &["Y"], &[]),
            node("Conv", &["Y", "W"], &["Z"], &[]),
            node("Relu", &["Z"], &["R"], &[]),
            node("MatMul", &["R", "M"], &["P"], &[]),
        ],
        &[
            tensor("W", &[1, 1, 1, 1], &[0.5], true, false),
            tensor("B", &[1], &[0.1], true, false),
            tensor("M", &[1, 1], &[2.0], true, false),
        ],
        &["Z", "P"],
        &["Y", "Z", "R"],
    );
    let (nodes, infos) = graph_of(&precision::mixed(&model).expect("rewritten"));
    let [x, w, b, y, z, r, m, p] = ["X", "W", "B", "Y", "Z", "R", "M", "P"]
        .map(|name| format!("{name}/retina_half"));
    let (half, single) = (Some(10), Some(1));
    assert_eq!(
        nodes,
        [
            expect("Cast", &["X"], &[&x], half),
            expect("Cast", &["W"], &[&w], half),
            expect("Cast", &["B"], &[&b], half),
            expect("Conv", &[&x, &w, &b], &[&y], None),
            // Y feeds the next convolution only, in half precision.
            expect("Conv", &[&y, &w], &[&z], None),
            // Z feeds Relu, left in single precision, and the graph's output.
            expect("Cast", &[&z], &["Z"], single),
            expect("Relu", &["Z"], &["R"], None),
            expect("Cast", &["R"], &[&r], half),
            expect("Cast", &["M"], &[&m], half),
            expect("MatMul", &[&r, &m], &[&p], None),
            expect("Cast", &[&p], &["P"], single),
        ]
    );
    assert_eq!(infos, ["Z", "R"], "Y is gone, Z and R are still there");
}

#[test]
fn mixed_precision_leaves_other_models_as_they_are() {
    let model = graph_model(&[node("Relu", &["X"], &["Y"], &[])], &[], &["Y"], &["Y"]);
    assert_eq!(precision::mixed(&model).expect("rewritten"), model);
}

#[test]
fn mixed_precision_refuses_what_it_cannot_rewrite() {
    let mut half = Vec::new();
    field(2, 0, &mut half);
    varint(10, &mut half);
    bytes(8, b"H", &mut half);
    bytes(9, &[0, 0x3c], &mut half);
    let halved = graph_model(
        &[node("Conv", &["X", "H"], &["Y"], &[])],
        &[half],
        &["Y"],
        &[],
    );
    assert!(
        precision::mixed(&halved).is_err(),
        "in half precision already"
    );

    let mut branch = Vec::new();
    bytes(1, b"then_branch", &mut branch);
    bytes(6, &[], &mut branch);
    let nested = graph_model(&[node("If", &["X"], &["Y"], &[branch])], &[], &["Y"], &[]);
    assert!(precision::mixed(&nested).is_err(), "a subgraph");

    assert!(precision::mixed(&[0xff, 0xff]).is_err(), "not a model");
    assert!(precision::mixed(&[]).is_err(), "no graph");
}

#[test]
fn a_hull_keeps_the_outermost_points_in_order() {
    let points = [
        (0.0, 0.0),
        (4.0, 0.0),
        (2.0, 1.0),
        (4.0, 3.0),
        (1.0, 2.0),
        (0.0, 3.0),
        (2.0, 2.0),
        (4.0, 3.0),
    ];
    let corners = hull(&points);
    assert_eq!(corners.len(), 4, "{corners:?}");
    for corner in [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)] {
        assert!(corners.contains(&corner), "{corner:?} in {corners:?}");
    }
    // Each corner turns the same way.
    let turns: Vec<f32> = (0..4)
        .map(|i| {
            let (o, a, b) = (corners[i], corners[(i + 1) % 4], corners[(i + 2) % 4]);
            (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
        })
        .collect();
    assert!(turns.iter().all(|turn| *turn > 0.0), "{turns:?}");
    assert_eq!(hull(&[(1.0, 1.0), (1.0, 1.0)]), vec![(1.0, 1.0)]);
}

#[test]
fn a_grown_polygon_is_what_a_square_kernel_dilates() {
    // A triangle, grown by 2: its box grows by 2 each way, and a point 2
    // past its slanted edge along both axes is on the grown edge.
    let grown = grow(&[(10.0, 10.0), (20.0, 10.0), (10.0, 20.0)], 2.0);
    let xs: Vec<f32> = grown.iter().map(|p| p.0).collect();
    let ys: Vec<f32> = grown.iter().map(|p| p.1).collect();
    let span = |values: &[f32]| {
        (
            values.iter().copied().fold(f32::MAX, f32::min),
            values.iter().copied().fold(f32::MIN, f32::max),
        )
    };
    assert_eq!((span(&xs), span(&ys)), ((8.0, 22.0), (8.0, 22.0)));
    let plane = coverage(&grown, (40, 40), 1.0);
    assert!(
        plane[17 * 40 + 17] > 0.4,
        "past the slanted edge, grown over"
    );
    assert_eq!(plane[19 * 40 + 19], 0.0);
}

#[test]
fn coverage_is_whole_inside_none_outside_and_ramps_at_the_edge() {
    let square = [(10.0, 10.0), (30.0, 10.0), (30.0, 20.0), (10.0, 20.0)];
    for polygon in [square.to_vec(), square.iter().rev().copied().collect()] {
        let plane = coverage(&polygon, (40, 30), 4.0);
        let at = |x: usize, y: usize| plane[y * 40 + x];
        assert_eq!(at(20, 15), 1.0, "inside");
        assert_eq!((at(2, 2), at(35, 25)), (0.0, 0.0), "outside");
        assert_eq!(at(10, 15), 0.5, "on the edge");
        assert_eq!(at(9, 15), 0.25, "a pixel out");
        assert_eq!(at(12, 15), 1.0, "half the feather in");
        assert_eq!(at(8, 15), 0.0, "half the feather out");
    }
    assert!(
        coverage(&[(1.0, 1.0), (5.0, 5.0)], (8, 8), 1.0)
            .iter()
            .all(|v| *v == 0.0)
    );
}

fn boxed(left: f32, top: f32, side: f32) -> Face {
    Face {
        bbox: [left, top, left + side, top + side],
        score: 0.9,
        landmarks: [(0.0, 0.0); 5],
    }
}

#[test]
fn faces_keep_their_tracks_as_they_move() {
    let mut tracker = Tracker::default();
    let first = tracker.follow(&[boxed(100.0, 100.0, 80.0), boxed(400.0, 120.0, 90.0)]);
    assert_eq!(first, [Track(0), Track(1)]);
    // Each drifts, and they come in the other order.
    for step in 1..10 {
        let shift = step as f32 * 4.0;
        let tracks = tracker.follow(&[
            boxed(400.0 - shift, 120.0, 90.0),
            boxed(100.0 + shift, 100.0, 80.0),
        ]);
        assert_eq!(tracks, [Track(1), Track(0)], "step {step}");
    }
    // A third face is a new track; one that jumps away is too.
    let tracks = tracker.follow(&[
        boxed(136.0, 100.0, 80.0),
        boxed(700.0, 300.0, 50.0),
        boxed(900.0, 120.0, 90.0),
    ]);
    assert_eq!(tracks, [Track(0), Track(2), Track(3)]);
}

#[test]
fn a_track_waits_for_its_face_as_long_as_its_patience() {
    let mut tracker = Tracker::new(0.3, 3);
    assert_eq!(tracker.follow(&[boxed(10.0, 10.0, 50.0)]), [Track(0)]);
    for _ in 0..3 {
        assert!(tracker.follow(&[]).is_empty());
    }
    assert_eq!(
        tracker.follow(&[boxed(12.0, 10.0, 50.0)]),
        [Track(0)],
        "back in time"
    );
    for _ in 0..4 {
        tracker.follow(&[]);
    }
    assert_eq!(
        tracker.follow(&[boxed(12.0, 10.0, 50.0)]),
        [Track(1)],
        "too late"
    );
}

#[test]
fn the_best_overlap_takes_a_track_first() {
    let mut tracker = Tracker::default();
    tracker.follow(&[boxed(100.0, 100.0, 100.0)]);
    // Two faces overlap the track; the closer keeps it.
    let tracks =
        tracker.follow(&[boxed(150.0, 100.0, 100.0), boxed(110.0, 100.0, 100.0)]);
    assert_eq!(tracks, [Track(1), Track(0)]);
}
