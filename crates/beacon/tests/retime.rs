//! Retiming in place: only `pts_adjustment` and the CRC change, the 33-bit
//! clock wraps, encrypted sections work, and malformed ones stay untouched.

mod common;

use beacon::{Error, SpliceInfoSection};
use common::*;

/// SCTE 35's scheduled `splice_insert` sample, splicing at 1,936,310,318.
const SPLICE_INSERT: &str = "fc302f000000000000fffff014054800008f7feffe7369c02efe0052ccf500000000000a0008435545490000013562dba30a";

fn retimed(sample: &str, ticks: i64) -> Vec<u8> {
    let mut section = hex(sample);
    beacon::retime(&mut section, ticks).unwrap();
    section
}

#[test]
fn only_pts_adjustment_and_the_crc_change() {
    let original = hex(SPLICE_INSERT);
    let section = retimed(SPLICE_INSERT, 90_000);
    assert!(crc_ok(&section));
    let crc = section.len() - 4;
    assert_eq!(section[..4], original[..4]);
    assert_eq!(section[9..crc], original[9..crc], "cw_index and on");
    assert_ne!(section[crc..], original[crc..]);

    let decoded = SpliceInfoSection::decode(&section).unwrap();
    assert_eq!(decoded.pts_adjustment, 90_000);
    assert_eq!(decoded.splice_time(), Some(1_936_310_318 + 90_000));
    let mut expected = SpliceInfoSection::decode(&original).unwrap();
    expected.pts_adjustment = 90_000;
    assert_eq!(decoded, expected);
}

#[test]
fn shifts_accumulate_and_wrap_with_the_33_bit_clock() {
    let modulus = 1_i64 << 33;
    let mut section = retimed(SPLICE_INSERT, modulus - 1);
    beacon::retime(&mut section, 2).unwrap();
    assert_eq!(
        SpliceInfoSection::decode(&section).unwrap().pts_adjustment,
        1
    );

    // A shift back before zero wraps, and so does the splice time.
    let section = retimed(SPLICE_INSERT, -2_000_000_000);
    let decoded = SpliceInfoSection::decode(&section).unwrap();
    assert_eq!(decoded.pts_adjustment, (modulus - 2_000_000_000) as u64);
    let wrapped = (1_936_310_318 - 2_000_000_000_i64).rem_euclid(modulus);
    assert_eq!(decoded.splice_time(), Some(wrapped as u64));

    // Whole wraps change nothing.
    assert_eq!(
        retimed(SPLICE_INSERT, 3 * modulus),
        hex(SPLICE_INSERT),
        "a multiple of 2^33"
    );
    let extreme = retimed(SPLICE_INSERT, i64::MIN);
    assert_eq!(
        SpliceInfoSection::decode(&extreme).unwrap().pts_adjustment,
        i64::MIN.rem_euclid(modulus) as u64
    );
}

#[test]
fn the_top_bit_of_pts_adjustment_shares_a_byte_with_the_encryption_fields() {
    let mut section = hex(SPLICE_INSERT);
    section[4] = 0x80 | (0x3F << 1); // encrypted_packet, encryption_algorithm 63
    fix_crc(&mut section);
    beacon::retime(&mut section, 1 << 32).unwrap();
    assert_eq!(section[4], 0x80 | (0x3F << 1) | 1);
    assert_eq!(section[5..9], [0, 0, 0, 0]);
    assert!(crc_ok(&section), "encrypted sections retime too");
    assert_eq!(SpliceInfoSection::decode(&section), Err(Error::Encrypted));
}

#[test]
fn malformed_sections_are_left_untouched() {
    let mut corrupt = hex(SPLICE_INSERT);
    corrupt[20] ^= 0x01;
    let before = corrupt.clone();
    assert!(matches!(
        beacon::retime(&mut corrupt, 90_000),
        Err(Error::CrcMismatch { .. })
    ));
    assert_eq!(corrupt, before);

    let mut padded = hex(SPLICE_INSERT);
    padded.push(0xFF);
    assert!(matches!(
        beacon::retime(&mut padded, 90_000),
        Err(Error::LengthMismatch { .. })
    ));
    let mut short = hex(SPLICE_INSERT)[..10].to_vec();
    assert!(matches!(
        beacon::retime(&mut short, 90_000),
        Err(Error::SectionTooShort { .. })
    ));
    let mut other_table = hex(SPLICE_INSERT);
    other_table[0] = 0x02;
    assert_eq!(
        beacon::retime(&mut other_table, 90_000),
        Err(Error::BadTableId(0x02))
    );
}
