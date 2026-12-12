use sha2::Digest;

#[derive(Clone)]
pub struct Sha256(sha2::Sha256);

impl Sha256 {
    pub fn new() -> Self {
        Self(sha2::Sha256::new())
    }

    pub fn update(&mut self, data: &[u8]) {
        Digest::update(&mut self.0, data);
    }

    pub fn finalize(self) -> [u8; 32] {
        self.0.finalize().into()
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize()
}

#[cfg(test)]
pub fn sha256d(data: &[u8]) -> [u8; 32] {
    sha256(&sha256(data))
}

#[cfg(test)]
mod tests {
    use super::{Sha256, sha256d};

    #[test]
    fn sha256d_empty_vector() {
        assert_eq!(
            hex(&sha256d(b"")),
            "5df6e0e2761359d30a8275058e299fcc0381534545f55cf43e41983f5d4c9456"
        );
    }

    #[test]
    fn sha256d_abc_vector() {
        assert_eq!(
            hex(&sha256d(b"abc")),
            "4f8b42c22dd3729b519ba6f68d2da7cc5b2d606d05daed5ad5128cc03e6c6358"
        );
    }

    #[test]
    fn sha256d_transaction_vector() {
        let tx = decode(
            "01000000010000000000000000000000000000000000000000000000000000000000000000ffffffff03010203ffffffff01010000000000000002515100000000",
        );
        assert_eq!(
            hex(&sha256d(&tx)),
            "3785c93a5eeeaa1bba1182a20d92835d4db7f23025b7f5cccd610f7465e5bdc9"
        );
        let mut streamed = Sha256::new();
        for byte in &tx {
            streamed.update(&[*byte]);
        }
        assert_eq!(
            hex(&streamed.finalize()),
            "b9fb59cba3bb1c3b80a24a8c37bf32b51cbd3a3d962e58d3c971a2e061f15ef7"
        );
    }

    fn decode(text: &str) -> Vec<u8> {
        let (pairs, _) = text.as_bytes().as_chunks::<2>();
        pairs
            .iter()
            .map(|pair| {
                let high = (pair[0] as char).to_digit(16).unwrap();
                let low = (pair[1] as char).to_digit(16).unwrap();
                ((high << 4) | low) as u8
            })
            .collect()
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }
}
