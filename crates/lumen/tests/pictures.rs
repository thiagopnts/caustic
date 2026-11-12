//! Pictures typed by memory: a GPU ladder on a thread-affine device.

mod common;

use std::cell::Cell;
use std::convert::Infallible;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use common::*;
use lumen::codec::{H264, NalUnits};
use lumen::frame::Frame;
use lumen::picture::{Memory, Picture, PictureFormat, PixelFormat};
use lumen::stage::{Emit, Stage, isolate_with};
use lumen::time::FrameRate;
use lumen::timecode::{Counting, Timecode};
use lumen::track::{TrackEvent, TrackId};

/// Device memory of a fake GPU: an id per allocation.
#[derive(Debug)]
enum Gpu {}

#[derive(Debug)]
struct DeviceBuffer {
    id: u64,
}

impl Memory for Gpu {
    type Buffer = Arc<DeviceBuffer>;
    const NAME: &'static str = "gpu";
}

/// A device context that must stay on the thread that created it.
type Context = Rc<Cell<u64>>;

fn allocate(context: &Context) -> Arc<DeviceBuffer> {
    let id = context.get();
    context.set(id + 1);
    Arc::new(DeviceBuffer { id })
}

struct Decode {
    context: Context,
}

impl Stage for Decode {
    type In = Frame<H264>;
    type Out = Picture<Gpu>;

    fn push(&mut self, frame: Frame<H264>, out: &mut impl Emit<Picture<Gpu>>) {
        out.emit(Picture {
            pts: frame.pts,
            flags: frame.flags,
            format: PictureFormat {
                pixels: PixelFormat::Nv12,
                width: 1920,
                height: 1080,
            },
            meta: frame.meta,
            buffer: allocate(&self.context),
        });
    }
}

struct Scale {
    height: u32,
    context: Context,
    inputs: Arc<Mutex<Vec<u64>>>,
}

impl Stage for Scale {
    type In = Picture<Gpu>;
    type Out = Picture<Gpu>;

    fn push(&mut self, picture: Picture<Gpu>, out: &mut impl Emit<Picture<Gpu>>) {
        self.inputs.lock().unwrap().push(picture.buffer.id);
        out.emit(Picture {
            format: PictureFormat {
                width: self.height * 16 / 9,
                height: self.height,
                ..picture.format
            },
            buffer: allocate(&self.context),
            ..picture
        });
    }
}

struct Encode {
    track: TrackId,
}

impl Stage for Encode {
    type In = Picture<Gpu>;
    type Out = TrackEvent;

    fn push(&mut self, picture: Picture<Gpu>, out: &mut impl Emit<TrackEvent>) {
        let payload = NalUnits::new(vec![Bytes::from_static(IDR)]);
        let mut frame =
            Frame::<H264>::new(picture.pts, payload).with_flags(picture.flags);
        frame.meta = picture.meta;
        out.emit(TrackEvent::frame(self.track, frame));
    }
}

#[test]
fn gpu_ladders_share_decoded_pictures_on_their_device_thread() {
    const HD: TrackId = TrackId(720);
    const SD: TrackId = TrackId(360);

    // Decode once, then scale and encode twice: one fused chain on the
    // device thread, built there so its context never crosses threads.
    let inputs = Arc::new(Mutex::new(Vec::new()));
    let seen = inputs.clone();
    let (mut device, worker) = isolate_with(
        "gpu0",
        move || {
            let context = Context::default();
            let rung = |height, track| {
                Scale {
                    height,
                    context: context.clone(),
                    inputs: seen.clone(),
                }
                .then(Encode { track })
            };
            Decode {
                context: context.clone(),
            }
            .then(rung(720, HD).fork(rung(360, SD)))
        },
        Vec::new(),
        8,
    )
    .unwrap();

    let counting = Counting::for_rate(FrameRate::FPS_29_97).unwrap();
    let mut never = |never: Infallible| match never {};
    for n in 0..3 {
        let mut frame = picture(n * 33, &[IDR]);
        frame.meta.insert(Timecode::from_frame(n as u32, counting));
        device.push(frame, &mut never);
    }
    drop(device);
    let events: Vec<TrackEvent> = worker.join().unwrap();

    // Both rungs read each decoded picture in place: same buffer, no copy.
    assert_eq!(*inputs.lock().unwrap(), [0, 0, 3, 3, 6, 6]);
    // Timecode survived decode, scale, and encode on both renditions.
    for id in [HD, SD] {
        let timecodes: Vec<String> = frames::<H264>(&events, id)
            .iter()
            .map(|frame| frame.meta.get::<Timecode>().unwrap().to_string())
            .collect();
        assert_eq!(timecodes, ["00:00:00;00", "00:00:00;01", "00:00:00;02"]);
    }
}
