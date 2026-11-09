//! Crypto round trips and RFC 3394 known-answer vectors.

use super::*;
use crate::packet::PacketEncryption;

// ---- RFC 3394 key-wrap vectors (rfc-editor.org/rfc/rfc3394 §4) ------------

fn h(s: &str) -> Vec<u8> {
    hex::decode(s).unwrap()
}

#[test]
fn key_wrap_rfc3394_128() {
    let kek = h("000102030405060708090A0B0C0D0E0F");
    let plaintext = h("00112233445566778899AABBCCDDEEFF");
    let expected = h("1FA68B0A8112B447AEF34BD8FB5A7B829D3E862371D2CFE5");
    assert_eq!(key_wrap(&kek, &plaintext).unwrap(), expected);
}

#[test]
fn key_unwrap_rfc3394_128() {
    let kek = h("000102030405060708090A0B0C0D0E0F");
    let ciphertext = h("1FA68B0A8112B447AEF34BD8FB5A7B829D3E862371D2CFE5");
    let expected = h("00112233445566778899AABBCCDDEEFF");
    assert_eq!(key_unwrap(&kek, &ciphertext).unwrap(), expected);
}

#[test]
fn key_wrap_rfc3394_192() {
    let kek = h("000102030405060708090A0B0C0D0E0F1011121314151617");
    let plaintext = h("00112233445566778899AABBCCDDEEFF");
    let expected = h("96778B25AE6CA435F92B5B97C050AED2468AB8A17AD84E5D");
    assert_eq!(key_wrap(&kek, &plaintext).unwrap(), expected);
}

#[test]
fn key_wrap_rfc3394_256() {
    let kek = h("000102030405060708090A0B0C0D0E0F101112131415161718191A1B1C1D1E1F");
    let plaintext = h("00112233445566778899AABBCCDDEEFF");
    let expected = h("64E8C3F9CE0F5BA263E9777905818A2A93C8191E7D6E8AE7");
    assert_eq!(key_wrap(&kek, &plaintext).unwrap(), expected);
}

#[test]
fn key_wrap_rfc3394_256_256() {
    let kek = h("000102030405060708090A0B0C0D0E0F101112131415161718191A1B1C1D1E1F");
    let plaintext = h("00112233445566778899AABBCCDDEEFF000102030405060708090A0B0C0D0E0F");
    let expected = h(
        "28C9F404C4B810F4CBCCB35CFB87F8263F5786E2D80ED326CBC7F0E71A99F43BFB988B9B7A02DD21",
    );
    assert_eq!(key_wrap(&kek, &plaintext).unwrap(), expected);
}

#[test]
fn key_wrap_unwrap_roundtrip() {
    let kek = h("000102030405060708090A0B0C0D0E0F");
    let original = h("DEADBEEFCAFEBABE1234567890ABCDEF");
    let wrapped = key_wrap(&kek, &original).unwrap();
    assert_eq!(key_unwrap(&kek, &wrapped).unwrap(), original);
}

#[test]
fn key_unwrap_wrong_key() {
    let kek1 = h("000102030405060708090A0B0C0D0E0F");
    let kek2 = h("FF0102030405060708090A0B0C0D0E0F");
    let plaintext = h("00112233445566778899AABBCCDDEEFF");
    let wrapped = key_wrap(&kek1, &plaintext).unwrap();
    assert!(matches!(
        key_unwrap(&kek2, &wrapped),
        Err(Error::UnwrapFailed)
    ));
}

#[test]
fn key_wrap_invalid_plaintext() {
    let kek = h("000102030405060708090A0B0C0D0E0F");
    assert!(matches!(
        key_wrap(&kek, &[1, 2, 3]),
        Err(Error::WrapPlaintext)
    ));
    assert!(matches!(key_wrap(&kek, &[]), Err(Error::WrapPlaintext)));
}

// ---- CTR ------------------------------------------------------------------

#[test]
fn ctr_encrypt_decrypt() {
    let ctx = Context::new(16).unwrap();
    let original = b"Hello, SRT World! This is test data for encryption.";

    let encrypted = ctx
        .encrypt_payload(original, &[], PacketEncryption::Even, 42)
        .unwrap();
    assert_ne!(&encrypted[..], &original[..], "ciphertext should differ");

    let decrypted = ctx
        .decrypt_payload(&encrypted, &[], PacketEncryption::Even, 42)
        .unwrap();
    assert_eq!(&decrypted[..], &original[..]);
}

#[test]
fn ctr_encrypt_decrypt_odd_key() {
    let ctx = Context::new(32).unwrap();
    let original = b"Test with AES-256 odd key";
    let encrypted = ctx
        .encrypt_payload(original, &[], PacketEncryption::Odd, 100)
        .unwrap();
    let decrypted = ctx
        .decrypt_payload(&encrypted, &[], PacketEncryption::Odd, 100)
        .unwrap();
    assert_eq!(&decrypted[..], &original[..]);
}

#[test]
fn ctr_wrong_sequence_number() {
    let ctx = Context::new(16).unwrap();
    let original = b"sequence number matters";
    let encrypted = ctx
        .encrypt_payload(original, &[], PacketEncryption::Even, 42)
        .unwrap();
    let decrypted = ctx
        .decrypt_payload(&encrypted, &[], PacketEncryption::Even, 43)
        .unwrap();
    assert_ne!(&decrypted[..], &original[..]);
}

#[test]
fn invalid_key_type() {
    let ctx = Context::new(16).unwrap();
    let data = b"test data";
    assert!(matches!(
        ctx.encrypt_payload(data, &[], PacketEncryption::None, 1),
        Err(Error::InvalidKey)
    ));
    assert!(matches!(
        ctx.decrypt_payload(data, &[], PacketEncryption::None, 1),
        Err(Error::InvalidKey)
    ));
}

// ---- Key material ---------------------------------------------------------

#[test]
fn key_material_roundtrip() {
    let passphrase = "my secret passphrase";
    let sender = Context::new(16).unwrap();
    let mut km = CifKeyMaterial::default();
    sender
        .marshal_km(&mut km, passphrase, PacketEncryption::Even)
        .unwrap();

    let mut receiver = Context::new(16).unwrap();
    receiver.unmarshal_km(&km, passphrase).unwrap();

    let original = b"shared key data";
    let encrypted = sender
        .encrypt_payload(original, &[], PacketEncryption::Even, 7)
        .unwrap();
    let decrypted = receiver
        .decrypt_payload(&encrypted, &[], PacketEncryption::Even, 7)
        .unwrap();
    assert_eq!(&decrypted[..], &original[..]);
}

#[test]
fn key_material_wrong_passphrase() {
    let sender = Context::new(16).unwrap();
    let mut km = CifKeyMaterial::default();
    sender
        .marshal_km(&mut km, "correct passphrase", PacketEncryption::Even)
        .unwrap();

    let mut receiver = Context::new(16).unwrap();
    assert!(matches!(
        receiver.unmarshal_km(&km, "wrong passphrase"),
        Err(Error::InvalidPassphrase)
    ));
}

#[test]
fn key_material_both_keys() {
    let passphrase = "both keys test";
    let sender = Context::new(16).unwrap();
    let mut km = CifKeyMaterial::default();
    sender
        .marshal_km(&mut km, passphrase, PacketEncryption::Both)
        .unwrap();
    assert_eq!(km.key_based_encryption, PacketEncryption::Both);

    let mut receiver = Context::new(16).unwrap();
    receiver.unmarshal_km(&km, passphrase).unwrap();

    for key in [PacketEncryption::Even, PacketEncryption::Odd] {
        let original = b"test data for both keys";
        let encrypted = sender.encrypt_payload(original, &[], key, 1).unwrap();
        let decrypted = receiver.decrypt_payload(&encrypted, &[], key, 1).unwrap();
        assert_eq!(&decrypted[..], &original[..], "key {key:?} roundtrip");
    }
}

#[test]
fn key_rotation() {
    let mut ctx = Context::new(16).unwrap();
    let original = b"pre rotation data";
    let enc1 = ctx
        .encrypt_payload(original, &[], PacketEncryption::Even, 1)
        .unwrap();

    ctx.generate_sek(PacketEncryption::Even).unwrap();

    let dec1 = ctx
        .decrypt_payload(&enc1, &[], PacketEncryption::Even, 1)
        .unwrap();
    assert_ne!(&dec1[..], &original[..], "rotated key should not decrypt");

    let enc2 = ctx
        .encrypt_payload(original, &[], PacketEncryption::Even, 2)
        .unwrap();
    let dec2 = ctx
        .decrypt_payload(&enc2, &[], PacketEncryption::Even, 2)
        .unwrap();
    assert_eq!(&dec2[..], &original[..]);
}

#[test]
fn invalid_key_length() {
    assert!(matches!(Context::new(20), Err(Error::InvalidKeySize(20))));
    assert!(Context::new(16).is_ok());
    assert!(Context::new(24).is_ok());
    assert!(Context::new(32).is_ok());
}

#[test]
fn generate_sek_invalid_key() {
    let mut ctx = Context::new(16).unwrap();
    assert!(matches!(
        ctx.generate_sek(PacketEncryption::None),
        Err(Error::InvalidKey)
    ));
}

#[test]
fn marshal_km_none_key() {
    let ctx = Context::new(16).unwrap();
    let mut km = CifKeyMaterial::default();
    assert!(matches!(
        ctx.marshal_km(&mut km, "passphrase", PacketEncryption::None),
        Err(Error::InvalidKey)
    ));
}

#[test]
fn unmarshal_km_none_key() {
    let mut ctx = Context::new(16).unwrap();
    let km = CifKeyMaterial {
        key_based_encryption: PacketEncryption::None,
        ..Default::default()
    };
    assert!(matches!(
        ctx.unmarshal_km(&km, "passphrase"),
        Err(Error::InvalidKey)
    ));
}

// ---- GCM ------------------------------------------------------------------

fn test_header(seq_no: u32, msg_no: u32, ts: u32, socket_id: u32) -> [u8; 16] {
    let mut buf = [0u8; 16];
    buf[0..4].copy_from_slice(&seq_no.to_be_bytes());
    buf[4..8].copy_from_slice(&msg_no.to_be_bytes());
    buf[8..12].copy_from_slice(&ts.to_be_bytes());
    buf[12..16].copy_from_slice(&socket_id.to_be_bytes());
    buf
}

#[test]
fn gcm_encrypt_decrypt() {
    let ctx = Context::new_with_mode(16, CipherMode::Gcm).unwrap();
    let original = b"GCM authenticated payload";
    let header = test_header(42, 1, 1000, 5555);
    let encrypted = ctx
        .encrypt_payload(original, &header, PacketEncryption::Even, 42)
        .unwrap();
    assert_eq!(encrypted.len(), original.len() + GCM_TAG_SIZE);
    let decrypted = ctx
        .decrypt_payload(&encrypted, &header, PacketEncryption::Even, 42)
        .unwrap();
    assert_eq!(&decrypted[..], &original[..]);
}

#[test]
fn gcm_auth_failure() {
    let ctx = Context::new_with_mode(16, CipherMode::Gcm).unwrap();
    let header = test_header(42, 1, 1000, 5555);
    let mut encrypted = ctx
        .encrypt_payload(b"tamper test data", &header, PacketEncryption::Even, 42)
        .unwrap();
    encrypted[0] ^= 0xFF;
    assert!(matches!(
        ctx.decrypt_payload(&encrypted, &header, PacketEncryption::Even, 42),
        Err(Error::AuthFailed)
    ));
}

#[test]
fn gcm_wrong_header() {
    let ctx = Context::new_with_mode(16, CipherMode::Gcm).unwrap();
    let header = test_header(42, 1, 1000, 5555);
    let encrypted = ctx
        .encrypt_payload(b"header mismatch test", &header, PacketEncryption::Even, 42)
        .unwrap();
    let wrong = test_header(42, 2, 1000, 5555);
    assert!(matches!(
        ctx.decrypt_payload(&encrypted, &wrong, PacketEncryption::Even, 42),
        Err(Error::AuthFailed)
    ));
}

#[test]
fn gcm_too_short() {
    let ctx = Context::new_with_mode(16, CipherMode::Gcm).unwrap();
    let header = test_header(1, 1, 100, 1111);
    assert!(matches!(
        ctx.decrypt_payload(&[0u8; 10], &header, PacketEncryption::Even, 1),
        Err(Error::AuthFailed)
    ));
}

#[test]
fn gcm_odd_key() {
    let ctx = Context::new_with_mode(32, CipherMode::Gcm).unwrap();
    let header = test_header(7, 1, 100, 1111);
    let original = b"odd key gcm";
    let encrypted = ctx
        .encrypt_payload(original, &header, PacketEncryption::Odd, 7)
        .unwrap();
    let decrypted = ctx
        .decrypt_payload(&encrypted, &header, PacketEncryption::Odd, 7)
        .unwrap();
    assert_eq!(&decrypted[..], &original[..]);
}

#[test]
fn gcm_key_rotation() {
    let mut ctx = Context::new_with_mode(16, CipherMode::Gcm).unwrap();
    let header = test_header(1, 1, 100, 1111);
    let enc1 = ctx
        .encrypt_payload(b"pre rotation GCM data", &header, PacketEncryption::Even, 1)
        .unwrap();
    ctx.generate_sek(PacketEncryption::Even).unwrap();
    assert!(matches!(
        ctx.decrypt_payload(&enc1, &header, PacketEncryption::Even, 1),
        Err(Error::AuthFailed)
    ));
    let original = b"post rotation";
    let enc2 = ctx
        .encrypt_payload(original, &header, PacketEncryption::Even, 2)
        .unwrap();
    let dec2 = ctx
        .decrypt_payload(&enc2, &header, PacketEncryption::Even, 2)
        .unwrap();
    assert_eq!(&dec2[..], &original[..]);
}

#[test]
fn gcm_key_material() {
    let passphrase = "gcm km passphrase";
    let sender = Context::new_with_mode(16, CipherMode::Gcm).unwrap();
    let mut km = CifKeyMaterial::default();
    sender
        .marshal_km(&mut km, passphrase, PacketEncryption::Even)
        .unwrap();
    assert_eq!(km.cipher, CipherMode::Gcm as u8);
    assert_eq!(km.authentication, 1);

    // A receiver starting in CTR mode should adopt GCM from the KM.
    let mut receiver = Context::new(16).unwrap();
    receiver.unmarshal_km(&km, passphrase).unwrap();
    assert_eq!(receiver.mode(), CipherMode::Gcm);

    let header = test_header(9, 1, 1, 1);
    let original = b"negotiated gcm";
    let encrypted = sender
        .encrypt_payload(original, &header, PacketEncryption::Even, 9)
        .unwrap();
    let decrypted = receiver
        .decrypt_payload(&encrypted, &header, PacketEncryption::Even, 9)
        .unwrap();
    assert_eq!(&decrypted[..], &original[..]);
}

#[test]
fn gcm_invalid_key_type() {
    let ctx = Context::new_with_mode(16, CipherMode::Gcm).unwrap();
    let header = test_header(1, 1, 100, 1111);
    let data = b"test data";
    assert!(matches!(
        ctx.encrypt_payload(data, &header, PacketEncryption::None, 1),
        Err(Error::InvalidKey)
    ));
    assert!(matches!(
        ctx.decrypt_payload(data, &header, PacketEncryption::None, 1),
        Err(Error::InvalidKey)
    ));
}

#[test]
fn mode_switch() {
    let mut ctx = Context::new(16).unwrap();
    assert_eq!(ctx.mode(), CipherMode::Ctr);
    ctx.set_mode(CipherMode::Gcm);
    assert_eq!(ctx.mode(), CipherMode::Gcm);

    let header = test_header(1, 1, 100, 1111);
    let original = b"mode switch test";
    let encrypted = ctx
        .encrypt_payload(original, &header, PacketEncryption::Even, 1)
        .unwrap();
    let decrypted = ctx
        .decrypt_payload(&encrypted, &header, PacketEncryption::Even, 1)
        .unwrap();
    assert_eq!(&decrypted[..], &original[..]);
}

// ---- GCM nonce ------------------------------------------------------------

#[test]
fn gcm_nonce_legacy_vs_modern() {
    let mut salt = [0u8; 16];
    for (i, b) in salt.iter_mut().enumerate() {
        *b = (i + 1) as u8;
    }
    assert_ne!(
        gcm_nonce(&salt, 12345, true),
        gcm_nonce(&salt, 12345, false)
    );
}

#[test]
fn gcm_nonce_modern_format() {
    let mut salt = [0u8; 16];
    for (i, b) in salt.iter_mut().enumerate() {
        *b = (i + 1) as u8;
    }
    let seq_no = 0x0102_0304;
    let nonce = gcm_nonce(&salt, seq_no, false);

    let mut expected = [0u8; GCM_NONCE_SIZE];
    expected[8..12].copy_from_slice(&seq_no.to_be_bytes());
    for i in 0..GCM_NONCE_SIZE {
        expected[i] ^= salt[i];
    }
    assert_eq!(nonce, expected);
}

#[test]
fn gcm_nonce_legacy_format() {
    let mut salt = [0u8; 16];
    for (i, b) in salt.iter_mut().enumerate() {
        *b = (i + 1) as u8;
    }
    let seq_no = 0x0102_0304;
    let nonce = gcm_nonce(&salt, seq_no, true);

    let mut iv = [0u8; 16];
    iv[12..16].copy_from_slice(&seq_no.to_be_bytes());
    for i in 0..16 {
        iv[i] ^= salt[i];
    }
    let mut expected = [0u8; GCM_NONCE_SIZE];
    expected.copy_from_slice(&iv[4..16]);
    assert_eq!(nonce, expected);
}

#[test]
fn gcm_nonce_deterministic() {
    let salt = [0xAB; 16];
    assert_eq!(gcm_nonce(&salt, 42, false), gcm_nonce(&salt, 42, false));
    assert_eq!(gcm_nonce(&salt, 42, true), gcm_nonce(&salt, 42, true));
}

#[test]
fn gcm_153_roundtrip() {
    // Two peers both in 1.5.3 legacy nonce mode must interoperate.
    let passphrase = "legacy gcm";
    let mut sender = Context::new_with_mode(16, CipherMode::Gcm).unwrap();
    sender.set_gcm_153(true);
    let mut km = CifKeyMaterial::default();
    sender
        .marshal_km(&mut km, passphrase, PacketEncryption::Even)
        .unwrap();
    let mut receiver = Context::new_with_mode(16, CipherMode::Gcm).unwrap();
    receiver.set_gcm_153(true);
    receiver.unmarshal_km(&km, passphrase).unwrap();

    let header = test_header(5, 1, 1, 1);
    let original = b"legacy nonce data";
    let encrypted = sender
        .encrypt_payload(original, &header, PacketEncryption::Even, 5)
        .unwrap();
    let decrypted = receiver
        .decrypt_payload(&encrypted, &header, PacketEncryption::Even, 5)
        .unwrap();
    assert_eq!(&decrypted[..], &original[..]);
}

// ---- SEK management -------------------------------------------------------

#[test]
fn clear_sek_even() {
    let mut ctx = Context::new(16).unwrap();
    assert!(ctx.sek(PacketEncryption::Even).is_some());
    ctx.clear_sek(PacketEncryption::Even);
    assert!(ctx.sek(PacketEncryption::Even).is_none());
    // The odd key is untouched.
    assert!(ctx.sek(PacketEncryption::Odd).is_some());
}

#[test]
fn clear_sek_odd() {
    let mut ctx = Context::new(16).unwrap();
    ctx.clear_sek(PacketEncryption::Odd);
    assert!(ctx.sek(PacketEncryption::Odd).is_none());
    assert!(ctx.sek(PacketEncryption::Even).is_some());
}

#[test]
fn salt_and_key_length() {
    let ctx = Context::new(24).unwrap();
    assert_eq!(ctx.key_length(), 24);
    assert_eq!(ctx.salt().len(), 16);
}

#[test]
fn marshal_km_fields() {
    let ctx = Context::new(32).unwrap();
    let mut km = CifKeyMaterial::default();
    ctx.marshal_km(&mut km, "pw", PacketEncryption::Even)
        .unwrap();
    assert_eq!(km.version, 1);
    assert_eq!(km.packet_type, 2);
    assert_eq!(km.sign, 0x2029);
    assert_eq!(km.stream_encapsulation, 2);
    assert_eq!(km.salt_len, 16);
    assert_eq!(km.key_len, 32);
    assert_eq!(km.cipher, CipherMode::Ctr as u8);
    assert_eq!(km.authentication, 0);
    assert_eq!(km.wrap.len(), 32 + 8); // one 32-byte key + 8-byte integrity prefix
}
