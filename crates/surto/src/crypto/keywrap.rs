//! RFC 3394 AES Key Wrap.
//!
//! Used by SRT to wrap the Stream Encryption Key(s) under a passphrase-derived
//! Key Encryption Key for exchange in the handshake's key-material extension.

use aes::cipher::{BlockDecrypt, BlockEncrypt, KeyInit, generic_array::GenericArray};
use aes::{Aes128, Aes192, Aes256};

use super::Error;

/// The default integrity IV from RFC 3394 §2.2.3.1.
const DEFAULT_IV: [u8; 8] = [0xA6; 8];

/// An AES block cipher over the three SRT-supported key sizes, exposing just
/// the single-block ECB operations the key-wrap algorithm needs.
#[non_exhaustive]
enum Aes {
    K128(Aes128),
    K192(Aes192),
    K256(Aes256),
}

impl Aes {
    fn new(kek: &[u8]) -> Result<Aes, Error> {
        Ok(match kek.len() {
            16 => Aes::K128(Aes128::new(GenericArray::from_slice(kek))),
            24 => Aes::K192(Aes192::new(GenericArray::from_slice(kek))),
            32 => Aes::K256(Aes256::new(GenericArray::from_slice(kek))),
            n => return Err(Error::InvalidKeySize(n)),
        })
    }

    fn encrypt_block(&self, block: &mut [u8; 16]) {
        let b = GenericArray::from_mut_slice(block);
        match self {
            Aes::K128(c) => c.encrypt_block(b),
            Aes::K192(c) => c.encrypt_block(b),
            Aes::K256(c) => c.encrypt_block(b),
        }
    }

    fn decrypt_block(&self, block: &mut [u8; 16]) {
        let b = GenericArray::from_mut_slice(block);
        match self {
            Aes::K128(c) => c.decrypt_block(b),
            Aes::K192(c) => c.decrypt_block(b),
            Aes::K256(c) => c.decrypt_block(b),
        }
    }
}

/// Wraps `plaintext` under `kek` using RFC 3394 AES Key Wrap.
///
/// `kek` must be a 16/24/32-byte AES key and `plaintext` a non-empty multiple
/// of 8 bytes. Returns ciphertext of `plaintext.len() + 8` bytes.
pub fn key_wrap(kek: &[u8], plaintext: &[u8]) -> Result<Vec<u8>, Error> {
    if plaintext.is_empty() || !plaintext.len().is_multiple_of(8) {
        return Err(Error::WrapPlaintext);
    }

    let cipher = Aes::new(kek)?;
    let n = plaintext.len() / 8;

    let mut a = DEFAULT_IV;
    let mut r = plaintext.to_vec();

    let mut b = [0u8; 16];
    for j in 0..6 {
        for i in 0..n {
            // B = AES(K, A || R[i])
            b[..8].copy_from_slice(&a);
            b[8..].copy_from_slice(&r[i * 8..(i + 1) * 8]);
            cipher.encrypt_block(&mut b);

            // A = MSB(64, B) XOR t, with t = n*j + i + 1
            let t = (n * j + i + 1) as u64;
            a.copy_from_slice(&b[..8]);
            let masked = u64::from_be_bytes(a) ^ t;
            a = masked.to_be_bytes();

            // R[i] = LSB(64, B)
            r[i * 8..(i + 1) * 8].copy_from_slice(&b[8..]);
        }
    }

    let mut out = Vec::with_capacity(8 + plaintext.len());
    out.extend_from_slice(&a);
    out.extend_from_slice(&r);
    Ok(out)
}

/// Unwraps `ciphertext` under `kek` using RFC 3394 AES Key Wrap.
///
/// Returns the plaintext of `ciphertext.len() - 8` bytes, or
/// [`Error::UnwrapFailed`] if the integrity check fails.
pub fn key_unwrap(kek: &[u8], ciphertext: &[u8]) -> Result<Vec<u8>, Error> {
    if ciphertext.len() < 16 || !ciphertext.len().is_multiple_of(8) {
        return Err(Error::UnwrapCiphertext);
    }

    let cipher = Aes::new(kek)?;
    let n = ciphertext.len() / 8 - 1;

    let mut a = [0u8; 8];
    a.copy_from_slice(&ciphertext[..8]);
    let mut r = ciphertext[8..].to_vec();

    let mut b = [0u8; 16];
    for j in (0..6).rev() {
        for i in (0..n).rev() {
            // (A XOR t) || R[i], with t = n*j + i + 1
            let t = (n * j + i + 1) as u64;
            let masked = u64::from_be_bytes(a) ^ t;
            b[..8].copy_from_slice(&masked.to_be_bytes());
            b[8..].copy_from_slice(&r[i * 8..(i + 1) * 8]);

            cipher.decrypt_block(&mut b);

            a.copy_from_slice(&b[..8]);
            r[i * 8..(i + 1) * 8].copy_from_slice(&b[8..]);
        }
    }

    if a != DEFAULT_IV {
        return Err(Error::UnwrapFailed);
    }
    Ok(r)
}
