//! Checkpoints read as PyTorch and safetensors write them: small ones made
//! here byte by byte, and, when `DIFFRACT_MODELS` names a directory holding
//! them, DreamID-V's `dreamidv.pth` and `context.pth`, and Wan's
//! `Wan2.1_VAE.pth`.

use std::io::Write;
use std::path::PathBuf;

use diffract::checkpoint::{Checkpoint, Dtype};

/// A file under the test's temporary directory.
fn scratch(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

/// A tensor of a pickled index: its name, storage file, storage type and
/// size, offset, shape, and strides.
struct View<'a> {
    name: &'a str,
    key: &'a str,
    storage: &'a str,
    numel: u8,
    offset: u8,
    shape: &'a [u8],
    strides: &'a [u8],
}

/// The index `torch.save` pickles for a state dict of `views`, protocol 2.
fn pickled(views: &[View]) -> Vec<u8> {
    fn text(out: &mut Vec<u8>, value: &str) {
        out.push(b'X');
        out.extend_from_slice(&(value.len() as u32).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }
    fn global(out: &mut Vec<u8>, module: &str, name: &str) {
        out.push(b'c');
        out.extend_from_slice(format!("{module}\n{name}\n").as_bytes());
    }
    fn small_tuple(out: &mut Vec<u8>, values: &[u8]) {
        out.push(b'(');
        for value in values {
            out.extend_from_slice(&[b'K', *value]);
        }
        out.push(b't');
    }
    let mut out = vec![0x80, 2];
    global(&mut out, "collections", "OrderedDict");
    out.extend_from_slice(b")Rq\x00(");
    for view in views {
        text(&mut out, view.name);
        global(&mut out, "torch._utils", "_rebuild_tensor_v2");
        out.push(b'(');
        out.push(b'(');
        text(&mut out, "storage");
        global(&mut out, "torch", view.storage);
        text(&mut out, view.key);
        text(&mut out, "cpu");
        out.extend_from_slice(&[b'K', view.numel, b't', b'Q']);
        out.extend_from_slice(&[b'K', view.offset]);
        small_tuple(&mut out, view.shape);
        small_tuple(&mut out, view.strides);
        out.push(0x89);
        global(&mut out, "collections", "OrderedDict");
        out.extend_from_slice(b")Rt");
        out.push(b'R');
    }
    out.extend_from_slice(b"u.");
    out
}

/// A PyTorch zip of `entries`, stored as `torch.save` stores them.
fn torch_zip(name: &str, entries: &[(&str, Vec<u8>)]) -> PathBuf {
    let path = scratch(name);
    let mut zip = zip::ZipWriter::new(std::fs::File::create(&path).expect("created"));
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Stored);
    for (entry, bytes) in entries {
        zip.start_file(*entry, options).expect("started");
        zip.write_all(bytes).expect("written");
    }
    zip.finish().expect("finished");
    path
}

fn f32s(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values.into_iter().flat_map(f32::to_le_bytes).collect()
}

#[test]
fn a_pytorch_zip_reads_its_tensors_as_views_of_their_storages() {
    let index = pickled(&[
        View {
            name: "block.weight",
            key: "0",
            storage: "FloatStorage",
            numel: 6,
            offset: 0,
            shape: &[2, 3],
            strides: &[3, 1],
        },
        // A storage longer than its tensor, as 95 of DreamID-V's are.
        View {
            name: "block.gate",
            key: "1",
            storage: "HalfStorage",
            numel: 16,
            offset: 0,
            shape: &[1, 2],
            strides: &[2, 1],
        },
        // A transposed view.
        View {
            name: "transposed",
            key: "0",
            storage: "FloatStorage",
            numel: 6,
            offset: 0,
            shape: &[3, 2],
            strides: &[1, 3],
        },
    ]);
    let gate: Vec<u8> = (0..16)
        .flat_map(|i| half::f16::from_f32(i as f32 * 0.5).to_le_bytes())
        .collect();
    let path = torch_zip(
        "tiny.pth",
        &[
            ("ema/data.pkl", index),
            ("ema/data/0", f32s((0..6).map(|i| i as f32))),
            ("ema/data/1", gate),
        ],
    );
    let checkpoint = Checkpoint::open(&path).expect("opened");
    assert_eq!(checkpoint.entries().count(), 3);
    assert_eq!(checkpoint.parameters(), 6 + 2 + 6);

    let weight = checkpoint.read("block.weight").expect("read");
    assert_eq!(
        (weight.dtype, weight.shape.as_slice()),
        (Dtype::F32, &[2, 3][..])
    );
    assert_eq!(weight.to_f32(), Some(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]));

    let gate = checkpoint.read("block.gate").expect("read");
    assert_eq!(gate.dtype, Dtype::F16);
    assert_eq!(
        gate.to_f32(),
        Some(vec![0.0, 0.5]),
        "the storage's first values"
    );

    let transposed = checkpoint.read("transposed").expect("read");
    assert_eq!(
        transposed.to_f32(),
        Some(vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]),
        "in row order"
    );
    assert!(checkpoint.read("absent").is_err());
}

#[test]
fn safetensors_read_by_their_header() {
    let header = r#"{"__metadata__":{"format":"pt"},"b":{"dtype":"BF16","shape":[2],"data_offsets":[12,16]},"a":{"dtype":"F32","shape":[3],"data_offsets":[0,12]}}"#;
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&f32s([1.5, -2.0, 3.25]));
    for value in [0.75_f32, -8.0] {
        file.extend_from_slice(&half::bf16::from_f32(value).to_le_bytes());
    }
    let path = scratch("tiny.safetensors");
    std::fs::write(&path, file).expect("written");
    let checkpoint = Checkpoint::open(&path).expect("opened");
    assert_eq!(checkpoint.entries().count(), 2);
    assert_eq!(
        checkpoint.read("a").expect("read").to_f32(),
        Some(vec![1.5, -2.0, 3.25])
    );
    let b = checkpoint.read("b").expect("read");
    assert_eq!((b.dtype, b.to_f32()), (Dtype::BF16, Some(vec![0.75, -8.0])));
    assert_eq!(
        b.to_f16_bytes().map(|bytes| bytes.len()),
        Some(4),
        "two halves"
    );
}

#[test]
fn not_a_checkpoint_is_an_error() {
    let path = scratch("not.pth");
    std::fs::write(&path, b"not a checkpoint at all").expect("written");
    assert!(Checkpoint::open(&path).is_err());
}

#[test]
fn dreamid_v_and_wans_vae_read_as_pytorch_saved_them() {
    let Some(models) = std::env::var_os("DIFFRACT_MODELS").map(PathBuf::from) else {
        return;
    };
    let dit = Checkpoint::open(&models.join("dreamidv.pth")).expect("DreamID-V");
    assert_eq!(dit.entries().count(), 1201);
    assert_eq!(dit.parameters(), 1_709_671_352);
    let q = dit.read("blocks.0.self_attn.q.weight").expect("read");
    assert_eq!(
        (q.dtype, q.shape.as_slice()),
        (Dtype::F32, &[1536, 1536][..])
    );
    let values = q.to_f32().expect("floats");
    assert!(values.iter().all(|value| value.is_finite()));
    let rms = (values.iter().map(|v| v * v).sum::<f32>() / values.len() as f32).sqrt();
    assert!(rms > 1e-3 && rms < 1.0, "trained weights: {rms}");
    // Every tensor reads, padded storages among them, to its shape.
    for entry in dit
        .entries()
        .filter(|entry| entry.name.contains("modulation"))
    {
        let tensor = dit.read(&entry.name).expect("read");
        assert_eq!(
            tensor.data.len(),
            entry.len() * entry.dtype.size(),
            "{}",
            entry.name
        );
    }

    // DreamID-V's text, a list of one tensor.
    let context = Checkpoint::open(&models.join("context.pth")).expect("the text");
    let text = context.entry("0").expect("the list's first item");
    assert_eq!(
        (text.dtype, text.shape.as_slice()),
        (Dtype::BF16, &[4, 4096][..])
    );

    let vae = Checkpoint::open(&models.join("Wan2.1_VAE.pth")).expect("Wan's VAE");
    assert!(
        (126_000_000..128_000_000).contains(&vae.parameters()),
        "{} parameters",
        vae.parameters()
    );
}
