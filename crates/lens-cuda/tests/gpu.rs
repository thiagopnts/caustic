//! On the GPU: pictures to the device and back, NVDEC decoding the codec
//! fixtures sample for sample as FFmpeg's software decoders do, NVENC
//! encoding what NVDEC then decodes back, and a transcode on a device worker
//! that keeps the frames' metadata. Each test returns early where there is
//! no NVIDIA driver or device, as on CI.

use bdtss::framing::TsDemux;
use bytes::Bytes;
use cleave::framing::{Av1Parser, Chunk, H264Parser, H265Parser};
use lens_cuda::{
    AnyDecoder, Decoder, Device, Download, Encoder, EncoderConfig, Error, Upload,
};
use lumen::codec::{
    Aac, AacConfig, AnyFrame, AudioParams, Av1, Codec, H264, H265, NalUnits,
};
use lumen::frame::{Frame, FrameFlags};
use lumen::meta::Metadata;
use lumen::picture::{Host, HostBuffer, Picture, PictureFormat, PixelFormat};
use lumen::stage::{Stage, isolate_with};
use lumen::time::{FrameRate, Timescale, Timestamp};
use lumen::timecode::{Counting, Timecode};
use lumen::track::{TrackEvent, TrackId, TrackInfo};

/// GPU 0, or `None` without one.
fn device() -> Option<Device> {
    match Device::open(0) {
        Ok(device) => Some(device),
        Err(Error::Load { .. } | Error::NoDevice { .. }) => None,
        Err(error) => panic!("the driver loads, but the device fails: {error}"),
    }
}

/// A fixture, from this crate's directory.
fn fixture(path: &str) -> Bytes {
    let path = format!("{}/{path}", env!("CARGO_MANIFEST_DIR"));
    Bytes::from(std::fs::read(path).expect("read the fixture"))
}

/// Runs `stage` over `inputs` and flushes it.
fn run<S: Stage>(mut stage: S, inputs: impl IntoIterator<Item = S::In>) -> Vec<S::Out> {
    let mut out = Vec::new();
    for input in inputs {
        stage.push(input, &mut out);
    }
    stage.flush(&mut out);
    out
}

fn frames<P: Stage<In = Chunk>>(parser: P, stream: &Bytes) -> Vec<P::Out> {
    run(parser, [Chunk::new(stream.clone())])
}

/// The H.264 frames of bdtss's clip, demuxed from its transport stream.
fn clip_video() -> Vec<Frame<H264>> {
    ts_video("../bdtss/testdata/bbb_clip.ts")
}

/// The H.264 frames of a transport stream, with the times its PES headers
/// give them.
fn ts_video(path: &str) -> Vec<Frame<H264>> {
    let events = run(TsDemux::new(), [fixture(path)]);
    events
        .into_iter()
        .filter_map(|event| match event {
            TrackEvent::Frame(_, frame) => H264::try_from_any(frame).ok(),
            _ => None,
        })
        .collect()
}

/// A `width`×`height` NV12 picture whose pattern moves with `n`.
fn pattern(n: u32, width: u32, height: u32) -> Picture<Host> {
    let (w, h) = (width as usize, height as usize);
    let luma: Vec<u8> = (0..h)
        .flat_map(|y| {
            (0..w).map(move |x| ((x + 2 * y + 4 * n as usize) % 220 + 16) as u8)
        })
        .collect();
    let chroma: Vec<u8> = (0..h.div_ceil(2))
        .flat_map(|y| (0..w).map(move |x| ((x / 2 * 3 + y * 5) % 200 + 28) as u8))
        .collect();
    Picture {
        pts: Timestamp::new(i64::from(n) * 3_003, Timescale::MPEG),
        flags: FrameFlags::NONE,
        format: PictureFormat {
            pixels: PixelFormat::Nv12,
            width,
            height,
        },
        meta: Metadata::default(),
        buffer: HostBuffer {
            planes: vec![Bytes::from(luma), Bytes::from(chroma)],
            strides: vec![w, w],
        },
    }
}

/// The mean absolute difference between two pictures' samples, luma and
/// chroma.
fn differences(a: &Picture<Host>, b: &Picture<Host>) -> [f64; 2] {
    [0, 1].map(|plane| {
        let (a, b) = (&a.buffer.planes[plane], &b.buffer.planes[plane]);
        assert_eq!(a.len(), b.len());
        let total: u64 = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| u64::from(x.abs_diff(*y)))
            .sum();
        total as f64 / a.len() as f64
    })
}

/// FNV-1a over the pictures' planes, as packed in host memory.
fn digest(pictures: &[Picture<Host>]) -> u64 {
    pictures
        .iter()
        .flat_map(|picture| &picture.buffer.planes)
        .flat_map(|plane| plane.iter())
        .fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

#[test]
fn pictures_go_to_the_gpu_and_back_unchanged() {
    let Some(device) = device() else { return };
    // An odd height has a last chroma row of its own.
    let sources: Vec<_> = [(64, 48), (30, 17)]
        .into_iter()
        .enumerate()
        .map(|(n, (width, height))| pattern(n as u32, width, height))
        .collect();
    let on_gpu = run(Upload::new(&device), sources.clone());
    assert_eq!(on_gpu.len(), 2);
    assert!(on_gpu[0].buffer.pitch() >= 64, "rows at the device's pitch");
    assert_eq!(
        on_gpu[0].buffer.plane_offset(1),
        Some(on_gpu[0].buffer.pitch() * 48)
    );
    let back = run(Download::new(&device), on_gpu);
    for (back, source) in back.iter().zip(&sources) {
        assert_eq!(back.format, source.format);
        assert_eq!(back.pts, source.pts);
        assert_eq!(back.buffer.planes, source.buffer.planes);
        assert_eq!(back.buffer.strides, source.buffer.strides);
    }
}

#[test]
fn nvdec_decodes_as_the_reference_decoder_does() {
    let Some(device) = device() else { return };

    /// Decodes `frames`, and checks a picture comes out for each, in
    /// presentation order, at the size the configuration gives, sample for
    /// sample what FFmpeg's software decoders make of the stream: the
    /// FNV-1a `reference` of `ffmpeg -i <fixture> -fps_mode passthrough -f
    /// rawvideo -pix_fmt <nv12 or p010le> -`.
    fn decodes<C: lens_cuda::Decodable>(
        device: &Device,
        frames: Vec<Frame<C>>,
        pixels: PixelFormat,
        reference: u64,
    ) {
        let video = frames
            .iter()
            .find_map(|frame| frame.config.as_deref())
            .and_then(|config| C::params(Some(config.clone())).video().copied())
            .expect("a configuration with a size");
        let mut presented: Vec<Timestamp> =
            frames.iter().map(|frame| frame.pts).collect();
        presented.sort();
        let pictures = run(Decoder::<C>::new(device).expect("NVDEC"), frames);
        assert_eq!(
            pictures
                .iter()
                .map(|picture| picture.pts)
                .collect::<Vec<_>>(),
            presented,
            "{}: a picture per frame, in presentation order",
            C::NAME
        );
        let format = pictures[0].format;
        assert_eq!(
            (format.pixels, format.width, format.height),
            (pixels, video.width, video.height),
            "{}",
            C::NAME
        );
        let back = run(Download::new(device), pictures);
        let got = digest(&back);
        assert!(
            got == reference,
            "{} at {}x{}: samples digesting to {got:#018x}, not the reference \
             decoder's {reference:#018x}",
            C::NAME,
            format.width,
            format.height
        );
    }

    // All but AV1 are cropped from a larger coded picture.
    decodes::<H264>(
        &device,
        frames(
            H264Parser::new(),
            &fixture("../cleave/testdata/h264_5994.h264"),
        ),
        PixelFormat::Nv12,
        0x9da9_11bd_d480_2fe1,
    );
    // B-frames in an elementary stream without timestamps, which cleave
    // stamps in the order frames come.
    decodes::<H265>(
        &device,
        frames(H265Parser::new(), &fixture("testdata/hevc_2997.h265")),
        PixelFormat::Nv12,
        0xfd1d_fc3d_a0f8_6ff2,
    );
    // x264's B-frames in a transport stream, whose frames carry their own
    // presentation times: NVDEC shows these pictures in presentation order,
    // but hands its timestamps out in the order packets came.
    decodes::<H264>(
        &device,
        ts_video("testdata/h264_bframes.ts"),
        PixelFormat::Nv12,
        0xada0_afd1_586e_6235,
    );
    // 1080p, with B-frames two deep, which its parameter sets leave unsaid.
    decodes::<H264>(
        &device,
        clip_video(),
        PixelFormat::Nv12,
        0x4491_b957_c345_a325,
    );
    // Ten bits a sample, at the top of two bytes.
    decodes::<H265>(
        &device,
        frames(H265Parser::new(), &fixture("testdata/hevc_main10.h265")),
        PixelFormat::P010,
        0xbe2e_7ed9_813d_79af,
    );
    // Frames decoded hidden, and shown by a later temporal unit.
    decodes::<Av1>(
        &device,
        frames(Av1Parser::new(), &fixture("testdata/av1_25.obu")),
        PixelFormat::Nv12,
        0x8834_49ed_664f_6138,
    );
}

#[test]
fn nvenc_encodes_what_nvdec_decodes_back() {
    let Some(device) = device() else { return };
    let config = EncoderConfig::new(8_000_000, Some(FrameRate::FPS_29_97));

    fn round_trip<C: lens_cuda::Encodable + lens_cuda::Decodable>(
        device: &Device,
        config: EncoderConfig,
        sources: &[Picture<Host>],
    ) {
        let PictureFormat { width, height, .. } = sources[0].format;
        let on_gpu = run(Upload::new(device), sources.to_vec());
        let frames = run(Encoder::<C>::new(device, config).expect("NVENC"), on_gpu);
        assert_eq!(
            frames.len(),
            sources.len(),
            "{}: a frame per picture",
            C::NAME
        );
        assert!(
            frames[0].flags.contains(FrameFlags::KEY),
            "{} starts on a keyframe",
            C::NAME
        );
        let video = frames[0]
            .config
            .as_deref()
            .and_then(|config| C::params(Some(config.clone())).video().copied())
            .expect("the first frame configures the track");
        assert_eq!((video.width, video.height), (width, height), "{}", C::NAME);
        assert_eq!(video.frame_rate, Some(FrameRate::FPS_29_97), "{}", C::NAME);
        for (frame, source) in frames.iter().zip(sources) {
            assert_eq!(frame.pts, source.pts, "{}", C::NAME);
            assert_eq!(frame.dts(), frame.pts, "{}: no reordering", C::NAME);
        }

        let pictures = run(Decoder::<C>::new(device).expect("NVDEC"), frames);
        let back = run(Download::new(device), pictures);
        assert_eq!(back.len(), sources.len(), "{}", C::NAME);
        for (n, (back, source)) in back.iter().zip(sources).enumerate() {
            assert_eq!(back.pts, source.pts, "{}", C::NAME);
            let [luma, chroma] = differences(back, source);
            assert!(
                luma < 4.0 && chroma < 4.0,
                "{} at {width}x{height}: picture {n} is {luma:.2} levels off in \
                 luma, and {chroma:.2} in chroma, on average",
                C::NAME
            );
        }
    }

    // Coded in whole blocks, 320x180 is cropped from 320x192, and H.265's
    // 320x240 from 320x256.
    for (width, height) in [(320, 180), (320, 240)] {
        let sources: Vec<_> = (0..30).map(|n| pattern(n, width, height)).collect();
        round_trip::<H264>(&device, config, &sources);
        round_trip::<H265>(&device, config, &sources);
    }
}

#[test]
fn an_encoder_without_a_frame_rate_measures_the_pictures_own() {
    let Some(device) = device() else { return };
    let sources: Vec<_> = (0..12).map(|n| pattern(n, 320, 180)).collect();
    let on_gpu = run(Upload::new(&device), sources.clone());
    let config = EncoderConfig::new(4_000_000, None);
    let frames = run(
        Encoder::<H264>::new(&device, config).expect("NVENC"),
        on_gpu,
    );
    assert_eq!(frames.len(), sources.len(), "the held picture too");
    assert!(frames[0].flags.contains(FrameFlags::KEY));
    let video = frames[0]
        .config
        .as_deref()
        .and_then(|config| H264::params(Some(config.clone())).video().copied())
        .expect("a configuration");
    assert_eq!(
        video.frame_rate,
        Some(FrameRate::FPS_29_97),
        "3003 ticks apart"
    );
    for (frame, source) in frames.iter().zip(&sources) {
        assert_eq!(frame.pts, source.pts);
    }
}

#[test]
fn any_decoder_decodes_the_codec_its_track_carries() {
    let Some(device) = device() else { return };
    let frames = frames(H265Parser::new(), &fixture("testdata/hevc_2997.h265"));
    let config = frames
        .iter()
        .find_map(|frame| frame.config.as_deref().cloned())
        .expect("a configuration");
    let track = TrackInfo::new::<H265>(TrackId(0x100), config, Timescale::MPEG);
    let count = frames.len();
    let any: Vec<AnyFrame> = frames.into_iter().map(H265::into_any).collect();
    let pictures = run(AnyDecoder::new(&device, &track).expect("NVDEC"), any);
    assert_eq!(pictures.len(), count);
    assert_eq!(pictures[0].format.pixels, PixelFormat::Nv12);

    let audio = AacConfig {
        audio_specific_config: Bytes::from_static(&[0x11, 0x90]),
        audio: AudioParams {
            sample_rate: 48_000,
            channels: 2,
            frame_samples: Some(1_024),
        },
    };
    let track = TrackInfo::new::<Aac>(TrackId(0x101), audio, Timescale::MPEG);
    assert!(matches!(
        AnyDecoder::new(&device, &track),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn a_decoder_joining_mid_stream_starts_from_its_tracks_configuration() {
    let Some(device) = device() else { return };
    let frames = frames(H265Parser::new(), &fixture("testdata/hevc_2997.h265"));
    let config = frames
        .iter()
        .find_map(|frame| frame.config.as_deref().cloned())
        .expect("a configuration");
    // From the second keyframe on, with no configuration on any frame and
    // no parameter sets in band, as a track whose frames carry neither.
    let joined: Vec<Frame<H265>> = frames
        .into_iter()
        .skip_while(|frame| !frame.flags.contains(FrameFlags::KEY))
        .skip(1)
        .skip_while(|frame| !frame.flags.contains(FrameFlags::KEY))
        .map(|mut frame| {
            frame.config = None;
            let units = frame
                .payload
                .units()
                .iter()
                .filter(|unit| {
                    !matches!(unit.first().map(|byte| (byte >> 1) & 0x3f), Some(32..=34))
                })
                .cloned()
                .collect();
            frame.payload = NalUnits::new(units);
            frame
        })
        .collect();
    assert!(joined.len() >= 6, "a later group: {}", joined.len());
    let count = joined.len();
    let unseeded = run(
        Decoder::<H265>::new(&device).expect("NVDEC"),
        joined.clone(),
    );
    assert!(unseeded.is_empty(), "nothing to decode with");
    let seeded = run(
        Decoder::<H265>::new(&device)
            .expect("NVDEC")
            .with_config(config),
        joined,
    );
    assert_eq!(
        seeded.len(),
        count,
        "every picture, from the first keyframe"
    );
}

#[test]
fn a_transcode_on_a_device_worker_keeps_each_frames_metadata() {
    if device().is_none() {
        return;
    }
    let counting = Counting::new(30, true).expect("drop-frame counting");
    // B-frames, which NVDEC shows in another order than they come in, each
    // with a timecode of its own.
    let mut sources = ts_video("testdata/h264_bframes.ts");
    for (n, frame) in sources.iter_mut().enumerate() {
        frame
            .meta
            .insert(Timecode::from_frame(1_000 + n as u32, counting));
    }
    let config = EncoderConfig::new(4_000_000, Some(FrameRate::FPS_29_97));
    // The device, and the stages on it, are built on the worker, where the
    // pictures stay; frames go in and out.
    let (mut transcode, worker) = isolate_with(
        "gpu0",
        move || {
            let device = Device::open(0).expect("the device");
            let decode = Decoder::<H264>::new(&device).expect("NVDEC");
            let encode = Encoder::<H264>::new(&device, config).expect("NVENC");
            decode.then(encode)
        },
        Vec::<Frame<H264>>::new(),
        64,
    )
    .expect("a worker");
    for frame in sources.clone() {
        transcode.push(frame, &mut Vec::new());
    }
    drop(transcode);
    let out = worker.join().expect("the worker not to panic");

    let mut want: Vec<(Timestamp, Option<Timecode>)> = sources
        .iter()
        .map(|frame| (frame.pts, frame.meta.get::<Timecode>().copied()))
        .collect();
    want.sort_by_key(|(pts, _)| *pts);
    let got: Vec<(Timestamp, Option<Timecode>)> = out
        .iter()
        .map(|frame| (frame.pts, frame.meta.get::<Timecode>().copied()))
        .collect();
    assert_eq!(
        got, want,
        "every frame, in presentation order, with its timecode"
    );
    assert!(out[0].config.is_some());
}

#[test]
fn a_device_that_is_not_there_is_an_error() {
    if device().is_none() {
        return;
    }
    assert!(matches!(
        Device::open(4_096),
        Err(Error::NoDevice { ordinal: 4_096, .. })
    ));
}

#[test]
fn the_codecs_name_what_they_are() {
    // Compiles anywhere: the decoder and encoder take the codecs NVIDIA's
    // engines handle.
    fn decodable<C: lens_cuda::Decodable>() -> &'static str {
        C::NAME
    }
    fn encodable<C: lens_cuda::Encodable>() -> &'static str {
        C::NAME
    }
    assert_eq!(
        [decodable::<H264>(), decodable::<H265>(), decodable::<Av1>()],
        ["H264", "H265", "Av1"]
    );
    assert_eq!([encodable::<H264>(), encodable::<H265>()], ["H264", "H265"]);
}
