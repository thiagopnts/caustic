//! FEC recovery, configuration, and compatibility tests.

use super::*;

fn cfg(cols: u32, rows: u32, layout: Layout, arq: ArqLevel) -> Config {
    Config {
        cols,
        rows,
        layout,
        arq,
        cols_only: false,
    }
}

// ---- Config ---------------------------------------------------------------

#[test]
fn parse_config() {
    assert_eq!(
        Config::parse("fec,cols:10").unwrap(),
        cfg(10, 1, Layout::Staircase, ArqLevel::OnReq)
    );
    assert_eq!(
        Config::parse("fec,cols:5,rows:3,layout:even,arq:always").unwrap(),
        cfg(5, 3, Layout::Even, ArqLevel::Always)
    );
    assert_eq!(
        Config::parse("fec,cols:8,arq:never").unwrap(),
        cfg(8, 1, Layout::Staircase, ArqLevel::Never)
    );

    for bad in [
        "",
        "xor,cols:5",
        "fec,rows:3",
        "fec,cols:1",
        "fec,cols:5,rows:0",
        "fec,cols:5,layout:random",
        "fec,cols:5,arq:maybe",
        "fec,cols:5,foo:bar",
        "fec,cols:abc",
        "fec,cols:5,rows:abc",
        "fec,nocolon",
    ] {
        assert!(Config::parse(bad).is_err(), "{bad:?} should be rejected");
    }
}

#[test]
fn format_config_roundtrips() {
    for c in [
        cfg(10, 5, Layout::Staircase, ArqLevel::OnReq),
        cfg(5, 1, Layout::Even, ArqLevel::Always), // rows:1 omitted
        cfg(8, 20, Layout::Even, ArqLevel::Never),
    ] {
        let parsed = Config::parse(&c.format()).unwrap();
        assert_eq!(parsed, c, "roundtrip {}", c.format());
    }
}

#[test]
fn negotiate_config() {
    let a = cfg(5, 3, Layout::Staircase, ArqLevel::OnReq);
    assert_eq!(a.negotiate(a).unwrap(), a);
    assert!(
        a.negotiate(cfg(10, 3, Layout::Staircase, ArqLevel::OnReq))
            .is_err()
    );
    assert!(
        a.negotiate(cfg(5, 5, Layout::Staircase, ArqLevel::OnReq))
            .is_err()
    );
    assert!(
        a.negotiate(cfg(5, 3, Layout::Even, ArqLevel::OnReq))
            .is_err()
    );
    assert!(
        a.negotiate(cfg(5, 3, Layout::Staircase, ArqLevel::Never))
            .is_err()
    );
}

#[test]
fn filter_name_extraction() {
    assert_eq!(filter_name("fec,cols:5,rows:3"), "fec");
    assert_eq!(filter_name("xor,cols:10"), "xor");
    assert_eq!(filter_name("fec"), "fec");
    assert_eq!(filter_name(""), "");
}

// ---- Sender ---------------------------------------------------------------

#[test]
fn sender_row_only() {
    let mut sender = FecSender::new(cfg(3, 1, Layout::Staircase, ArqLevel::OnReq), 10, 0);
    for i in 0..3u32 {
        sender.feed_source(i, (i + 1) * 100, 0, &[(i + 1) as u8, (i + 2) as u8]);
    }
    let (data, idx, seq, _) = sender.pack_control_packet().expect("FEC after 3 packets");
    assert_eq!(idx, -1, "row FEC");
    assert!(data.len() >= EXTRA_HEADER_SIZE);
    assert_eq!(seq, 2, "FEC shares last data seqno");
    assert_eq!(data[0], 0xFF, "group index byte -1");
    assert!(sender.pack_control_packet().is_none());
}

#[test]
fn sender_2d() {
    let mut sender = FecSender::new(cfg(3, 2, Layout::Even, ArqLevel::OnReq), 10, 0);
    let (mut row_fec, mut col_fec) = (0, 0);
    for i in 0..6u32 {
        sender.feed_source(i, i * 100, 0, &[i as u8]);
        while let Some((_, idx, _, _)) = sender.pack_control_packet() {
            if idx == -1 {
                row_fec += 1;
            } else {
                col_fec += 1;
            }
        }
    }
    assert_eq!(row_fec, 2);
    assert_eq!(col_fec, 3);
}

#[test]
fn cols_only_suppresses_row_fec() {
    let mut c = cfg(3, 2, Layout::Even, ArqLevel::OnReq);
    c.cols_only = true;
    let mut sender = FecSender::new(c, 10, 0);
    let (mut row_fec, mut col_fec) = (0, 0);
    for i in 0..6u32 {
        sender.feed_source(i, i * 100, 0, &[i as u8]);
        while let Some((_, idx, _, _)) = sender.pack_control_packet() {
            if idx == -1 {
                row_fec += 1;
            } else {
                col_fec += 1;
            }
        }
    }
    assert_eq!(row_fec, 0);
    assert_eq!(col_fec, 3);
}

#[test]
fn cols_only_row_only_config_emits_nothing() {
    let mut c = cfg(3, 1, Layout::Staircase, ArqLevel::OnReq);
    c.cols_only = true;
    let mut sender = FecSender::new(c, 10, 0);
    let mut fec = 0;
    for i in 0..6u32 {
        sender.feed_source(i, i * 100, 0, &[i as u8]);
        while sender.pack_control_packet().is_some() {
            fec += 1;
        }
    }
    assert_eq!(fec, 0);
}

// ---- Receiver -------------------------------------------------------------

/// Drains all FEC packets emitted across one full feed of `payloads`.
fn collect_fec(
    sender: &mut FecSender,
    payloads: &[Vec<u8>],
    ts: &[u32],
) -> Vec<(Vec<u8>, i8, u32, u32)> {
    let mut out = Vec::new();
    for (i, p) in payloads.iter().enumerate() {
        sender.feed_source(i as u32, ts[i], 0, p);
        while let Some(pkt) = sender.pack_control_packet() {
            out.push(pkt);
        }
    }
    out
}

#[test]
fn receiver_row_recovery() {
    let c = cfg(3, 1, Layout::Staircase, ArqLevel::OnReq);
    let payloads = vec![
        vec![0x01, 0x02, 0x03],
        vec![0x10, 0x20, 0x30], // lost
        vec![0xA0, 0xB0, 0xC0],
    ];
    let ts = [100, 200, 300];
    let mut sender = FecSender::new(c, 10, 0);
    let fec = collect_fec(&mut sender, &payloads, &ts);
    let (fec_data, _, fec_seq, fec_ts) = fec[0].clone();

    let mut rx = FecReceiver::new(c, 10, 0);
    let (rec, _, pt) = rx.receive(0, ts[0], 0, 1, &payloads[0]);
    assert!(pt && rec.is_empty());
    let (rec, _, pt) = rx.receive(2, ts[2], 0, 3, &payloads[2]);
    assert!(pt && rec.is_empty());

    let (rec, _, pt) = rx.receive(fec_seq, fec_ts, 0, 0, &fec_data);
    assert!(!pt);
    assert_eq!(rec.len(), 1);
    assert_eq!(rec[0].seq_no, 1);
    assert_eq!(rec[0].timestamp, ts[1]);
    assert_eq!(rec[0].payload, payloads[1]);
}

#[test]
fn receiver_column_recovery() {
    let c = cfg(3, 2, Layout::Even, ArqLevel::OnReq);
    let payloads: Vec<Vec<u8>> = (0..6)
        .map(|i| vec![(i * 10) as u8, (i * 10 + 1) as u8])
        .collect();
    let ts: Vec<u32> = (0..6).map(|i| (i + 1) * 100).collect();
    let mut sender = FecSender::new(c, 10, 0);
    let fec = collect_fec(&mut sender, &payloads, &ts);
    let col0 = fec.iter().find(|f| f.1 == 0).expect("column 0 FEC");

    let mut rx = FecReceiver::new(c, 10, 0);
    for i in 0..6 {
        if i == 3 {
            continue; // lost
        }
        rx.receive(i as u32, ts[i], 0, (i + 1) as u32, &payloads[i]);
    }
    let (rec, _, pt) = rx.receive(col0.2, col0.3, 0, 0, &col0.0);
    assert!(!pt);
    assert_eq!(rec.len(), 1);
    assert_eq!(rec[0].seq_no, 3);
    assert_eq!(rec[0].payload, payloads[3]);
}

#[test]
fn receiver_staircase_column_recovery() {
    let c = cfg(3, 2, Layout::Staircase, ArqLevel::OnReq);
    let payloads: Vec<Vec<u8>> = (0..6)
        .map(|i| vec![(i * 11 + 1) as u8, (i * 11 + 2) as u8])
        .collect();
    let ts: Vec<u32> = (0..6).map(|i| (i + 1) * 100).collect();
    let mut sender = FecSender::new(c, 10, 0);
    let fec = collect_fec(&mut sender, &payloads, &ts);
    let col0 = fec.iter().find(|f| f.1 == 0).expect("column 0 FEC");

    let mut rx = FecReceiver::new(c, 10, 0);
    for i in 1..6 {
        rx.receive(i as u32, ts[i], 0, (i + 1) as u32, &payloads[i]);
    }
    let (rec, _, _) = rx.receive(col0.2, col0.3, 0, 0, &col0.0);
    assert_eq!(rec.len(), 1);
    assert_eq!(rec[0].seq_no, 0);
}

#[test]
fn receiver_data_before_fec() {
    let c = cfg(3, 1, Layout::Staircase, ArqLevel::OnReq);
    let payloads = [vec![0xDE, 0xAD], vec![0xBE, 0xEF], vec![0xCA, 0xFE]];
    let mut sender = FecSender::new(c, 10, 0);
    for (i, p) in payloads.iter().enumerate() {
        sender.feed_source(i as u32, (i as u32) * 100, 0, p);
    }
    let (fec_data, _, fec_seq, fec_ts) = sender.pack_control_packet().unwrap();

    let mut rx = FecReceiver::new(c, 10, 0);
    rx.receive(0, 0, 0, 1, &payloads[0]);
    rx.receive(2, 200, 0, 3, &payloads[2]);
    let (rec, _, _) = rx.receive(fec_seq, fec_ts, 0, 0, &fec_data);
    assert_eq!(rec.len(), 1);
    assert_eq!(rec[0].seq_no, 1);
}

#[test]
fn receiver_duplicate() {
    let c = cfg(3, 1, Layout::Staircase, ArqLevel::OnReq);
    let mut rx = FecReceiver::new(c, 10, 0);
    rx.receive(0, 100, 0, 1, &[0x01, 0x02]);
    let (rec, _, pt) = rx.receive(0, 100, 0, 1, &[0x01, 0x02]);
    assert!(pt);
    assert!(rec.is_empty());
}

#[test]
fn receiver_no_loss() {
    let c = cfg(3, 1, Layout::Staircase, ArqLevel::OnReq);
    let payloads = [vec![1u8], vec![2u8], vec![3u8]];
    let mut sender = FecSender::new(c, 10, 0);
    for (i, p) in payloads.iter().enumerate() {
        sender.feed_source(i as u32, (i as u32) * 100, 0, p);
    }
    let (fec_data, _, fec_seq, fec_ts) = sender.pack_control_packet().unwrap();

    let mut rx = FecReceiver::new(c, 10, 0);
    for (i, p) in payloads.iter().enumerate() {
        rx.receive(i as u32, (i as u32) * 100, 0, (i + 1) as u32, p);
    }
    let (rec, _, pt) = rx.receive(fec_seq, fec_ts, 0, 0, &fec_data);
    assert!(!pt);
    assert!(rec.is_empty());
}

#[test]
fn receiver_short_fec_packet() {
    let c = cfg(3, 1, Layout::Staircase, ArqLevel::OnReq);
    let mut rx = FecReceiver::new(c, 10, 0);
    let (rec, _, pt) = rx.receive(0, 100, 0, 0, &[0xAA]);
    assert!(!pt);
    assert!(rec.is_empty());
}

#[test]
fn receiver_old_seq_no() {
    let c = cfg(3, 1, Layout::Staircase, ArqLevel::OnReq);
    let mut rx = FecReceiver::new(c, 10, 100); // ISN 100
    let (rec, _, pt) = rx.receive(50, 100, 0, 1, &[0x01]);
    assert!(pt);
    assert!(rec.is_empty());
}

// ---- C++ compat -----------------------------------------------------------

/// Deterministic xorshift payload generator for reproducible recovery tests.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Builds 7 source packets with random-length payloads, as in the C++ Rebuild
/// setup.
fn build_sources(seed: u64, isn: u32) -> Vec<(u32, u32, Vec<u8>)> {
    let plsize = 1316usize;
    let min_size = 732usize;
    let mut rng = Rng(seed);
    let mut out = Vec::new();
    let mut ts = 10u32;
    for i in 0..7 {
        let length = min_size + rng.below(plsize - min_size - 1);
        let payload: Vec<u8> = (0..length).map(|_| (rng.below(255)) as u8).collect();
        out.push((isn + i as u32, ts, payload));
        ts += 10;
    }
    out
}

#[test]
fn cppcompat_config_exchange_faux() {
    for bad in [
        "FEC,Cols:20",
        "fec,cols:-10",
        "fec,cols:10,rows:0",
        "fec,cols:10,rows:-1",
        "fec,cols:10,layout:stairwars",
        "fec,cols:10,arq:sometimes",
        "fec,cols:10,weight:2",
    ] {
        assert!(Config::parse(bad).is_err(), "{bad:?} must be rejected");
    }
}

#[test]
fn cppcompat_prepare() {
    let c = cfg(7, 1, Layout::Staircase, ArqLevel::OnReq);
    let mut sender = FecSender::new(c, 1316, 123456);
    for (seq, ts, payload) in build_sources(42, 123456) {
        sender.feed_source(seq, ts, 0, &payload);
    }
    assert!(sender.pack_control_packet().is_some());
    assert!(sender.pack_control_packet().is_none());
}

#[test]
fn cppcompat_rebuild() {
    let isn = 123456u32;
    let c = cfg(7, 1, Layout::Staircase, ArqLevel::OnReq);
    let sources = build_sources(0xC0FFEE, isn);

    let mut sender = FecSender::new(c, 1316, isn);
    for (seq, ts, payload) in &sources {
        sender.feed_source(*seq, *ts, 0, payload);
    }
    let (fec_data, fec_idx, fec_seq, fec_ts) = sender.pack_control_packet().unwrap();
    assert_eq!(fec_idx, -1);

    let mut rx = FecReceiver::new(c, 1316, isn);
    for (i, (seq, ts, payload)) in sources.iter().enumerate() {
        if i == 4 {
            continue; // lost
        }
        let (rec, _, pt) = rx.receive(*seq, *ts, 0, (i + 1) as u32, payload);
        assert!(pt);
        assert!(rec.is_empty());
    }
    let (rec, _, pt) = rx.receive(fec_seq, fec_ts, 0, 0, &fec_data);
    assert!(!pt);
    assert_eq!(rec.len(), 1);
    assert_eq!(rec[0].seq_no, sources[4].0);
    assert_eq!(rec[0].timestamp, sources[4].1);
    assert_eq!(rec[0].payload, sources[4].2);
}

#[test]
fn cppcompat_no_rebuild() {
    let isn = 123456u32;
    let c = cfg(7, 1, Layout::Staircase, ArqLevel::OnReq);
    let sources = build_sources(0xC0FFEE, isn);

    let mut sender = FecSender::new(c, 1316, isn);
    for (seq, ts, payload) in &sources {
        sender.feed_source(*seq, *ts, 0, payload);
    }
    let (fec_data, _, fec_seq, fec_ts) = sender.pack_control_packet().unwrap();

    let mut rx = FecReceiver::new(c, 1316, isn);
    for (i, (seq, ts, payload)) in sources.iter().enumerate() {
        if i == 4 || i == 6 {
            continue; // two losses in one row group
        }
        rx.receive(*seq, *ts, 0, (i + 1) as u32, payload);
    }
    let (rec, _, pt) = rx.receive(fec_seq, fec_ts, 0, 0, &fec_data);
    assert!(!pt);
    assert!(rec.is_empty(), "two losses are irrecoverable");
}

#[test]
fn cppcompat_config_negotiation() {
    let a = cfg(10, 10, Layout::Staircase, ArqLevel::OnReq);
    let b = cfg(20, 1, Layout::Staircase, ArqLevel::Never);
    assert!(a.negotiate(b).is_err());

    let cc = cfg(10, 10, Layout::Staircase, ArqLevel::Never);
    assert_eq!(cc.negotiate(cc).unwrap(), cc);
    assert_eq!(Config::parse(&cc.format()).unwrap(), cc);
}

#[test]
fn parse_rejects_out_of_bounds_dimensions() {
    // Lower bounds (existing behaviour).
    assert!(matches!(
        Config::parse("fec,cols:1"),
        Err(Error::ColsTooSmall(1))
    ));
    assert!(matches!(
        Config::parse("fec,cols:10,rows:0"),
        Err(Error::RowsNotPositive(0))
    ));
    // Upper bounds (DoS guard): cols capped at MAX_COLS, rows at MAX_ROWS.
    assert!(matches!(
        Config::parse("fec,cols:1000000,rows:2"),
        Err(Error::ColsTooLarge(1000000))
    ));
    assert!(matches!(
        Config::parse(&format!("fec,cols:{}", MAX_COLS as u64 + 1)),
        Err(Error::ColsTooLarge(_))
    ));
    assert!(matches!(
        Config::parse(&format!("fec,cols:10,rows:{}", MAX_ROWS as u64 + 1)),
        Err(Error::RowsTooLarge(_))
    ));
    // The maxima themselves parse.
    assert!(Config::parse(&format!("fec,cols:{MAX_COLS}")).is_ok());
    assert!(Config::parse(&format!("fec,cols:10,rows:{MAX_ROWS}")).is_ok());
}

#[test]
fn cppcompat_config_full_round_trip() {
    for (c1, c2, want) in [
        (
            "fec,cols:10,rows:20,arq:never,layout:even",
            "fec,layout:even,rows:20,cols:10,arq:never",
            cfg(10, 20, Layout::Even, ArqLevel::Never),
        ),
        (
            "fec,cols:10,rows:20,arq:always,layout:even",
            "fec,layout:even,rows:20,cols:10,arq:always",
            cfg(10, 20, Layout::Even, ArqLevel::Always),
        ),
    ] {
        let cfg1 = Config::parse(c1).unwrap();
        let cfg2 = Config::parse(c2).unwrap();
        assert_eq!(cfg1, cfg2);
        assert_eq!(cfg1, want);
        assert_eq!(cfg1.negotiate(cfg2).unwrap(), want);
    }
}

// ---- Filter factory registry tests ---------------------------------------

/// A custom factory delegating to the FEC pair, for registry tests. Each test
/// uses a unique registration name so the shared global registry isn't
/// contaminated across the parallel test run.
fn alias_factory(
    cfg: Config,
    payload_size: usize,
    isn: u32,
) -> Result<(FecSender, FecReceiver), Error> {
    Ok((
        FecSender::new(cfg, payload_size, isn),
        FecReceiver::new(cfg, payload_size, isn),
    ))
}

#[test]
fn registry_register_and_lookup() {
    // `TestFilterRegistryRegisterAndLookup`: a registered factory is found and
    // is invokable.
    register("testfilter", alias_factory);
    let factory =
        lookup("testfilter").expect("lookup should find registered 'testfilter'");
    let c = Config {
        cols: 3,
        rows: 1,
        ..Config::default()
    };
    assert!(
        factory(c, 1316, 0).is_ok(),
        "custom factory should construct"
    );
    unregister("testfilter");
}

#[test]
fn registry_lookup_builtin_fec() {
    // `TestFilterRegistryLookupBuiltIn`: "fec" is seeded by the registry init.
    assert!(lookup("fec").is_some(), "built-in 'fec' must be registered");
}

#[test]
fn registry_lookup_unknown() {
    // `TestFilterRegistryLookupUnknown`: an unregistered name yields None.
    assert!(lookup("nonexistent-filter-name").is_none());
}

#[test]
fn parse_accepts_registered_alias() {
    register("myaliasfilter", alias_factory);
    let cfg = Config::parse("myaliasfilter,cols:10,rows:5").unwrap();
    assert_eq!(cfg.cols, 10);
    assert_eq!(cfg.rows, 5);
    unregister("myaliasfilter");
}

#[test]
fn parse_rejects_truly_unknown_filter() {
    assert!(matches!(
        Config::parse("bogus-unregistered,cols:10"),
        Err(Error::UnknownFilter(_))
    ));
}
