//! Minimal `.npy` (format 1.0 to 3.0) reader for 2-D C-order numeric arrays and writer for `f32` arrays.

use std::fmt;
use std::path::Path;

#[derive(Debug)]
pub enum NpyError {
    Io(std::io::Error),
    Format(String),
}

impl fmt::Display for NpyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "io: {e}"),
            Self::Format(s) => write!(f, "npy: {s}"),
        }
    }
}
impl std::error::Error for NpyError {}
impl From<std::io::Error> for NpyError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

fn bad<T>(s: impl Into<String>) -> Result<T, NpyError> {
    Err(NpyError::Format(s.into()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    I32,
    U32,
    I64,
    F32,
    F64,
}

impl Dtype {
    fn size(self) -> usize {
        match self {
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::F64 => 8,
        }
    }
}

/// A parsed array: shape plus the raw little-endian payload.
pub struct Npy {
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    raw: Vec<u8>,
}

fn field<'a>(h: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("'{key}':");
    let i = h.find(&pat)? + pat.len();
    Some(h[i..].trim_start())
}

/// Parses the bytes of an `.npy` file.
pub fn parse(bytes: &[u8]) -> Result<Npy, NpyError> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return bad("not an npy file");
    }
    let (hlen, start): (usize, usize) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 if bytes.len() >= 12 => (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        ),
        v => return bad(format!("unsupported version {v}")),
    };
    let end = start.checked_add(hlen).filter(|&e| e <= bytes.len());
    let Some(end) = end else {
        return bad("truncated header");
    };
    let h = std::str::from_utf8(&bytes[start..end])
        .map_err(|_| NpyError::Format("header is not utf-8".into()))?;
    let d = field(h, "descr").ok_or_else(|| NpyError::Format("no descr".into()))?;
    let q = d.chars().next().filter(|c| *c == '\'' || *c == '"');
    let Some(q) = q else {
        return bad("structured dtypes are not supported");
    };
    let descr = d[1..].split(q).next().unwrap_or("");
    let dtype = match descr {
        "<i4" | "|i4" => Dtype::I32,
        "<u4" | "|u4" => Dtype::U32,
        "<i8" | "|i8" => Dtype::I64,
        "<f4" | "|f4" => Dtype::F32,
        "<f8" | "|f8" => Dtype::F64,
        o => {
            return bad(format!(
                "unsupported dtype {o:?} (need little-endian i4, u4, i8, f4 or f8)"
            ))
        }
    };
    let fo =
        field(h, "fortran_order").ok_or_else(|| NpyError::Format("no fortran_order".into()))?;
    if !fo.starts_with("False") {
        return bad("fortran_order arrays are not supported; save with np.ascontiguousarray");
    }
    let sh = field(h, "shape").ok_or_else(|| NpyError::Format("no shape".into()))?;
    let Some(inner) = sh.strip_prefix('(').and_then(|s| s.split(')').next()) else {
        return bad("bad shape");
    };
    let mut shape = Vec::new();
    for t in inner.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        shape.push(
            t.parse::<usize>()
                .map_err(|_| NpyError::Format(format!("bad shape entry {t:?}")))?,
        );
    }
    let count = shape.iter().try_fold(1usize, |a, &x| a.checked_mul(x));
    let Some(count) = count else {
        return bad("shape overflows");
    };
    let payload = &bytes[end..];
    if payload.len() != count * dtype.size() {
        return bad(format!(
            "payload is {} bytes, shape {shape:?} needs {}",
            payload.len(),
            count * dtype.size()
        ));
    }
    Ok(Npy {
        shape,
        dtype,
        raw: payload.to_vec(),
    })
}

impl Npy {
    /// `(rows, cols)` of a 2-D array.
    pub fn dims2(&self) -> Result<(usize, usize), NpyError> {
        match self.shape[..] {
            [r, c] => Ok((r, c)),
            _ => bad(format!("expected a 2-D array, got shape {:?}", self.shape)),
        }
    }

    fn chunks(&self) -> impl Iterator<Item = &[u8]> {
        self.raw.chunks_exact(self.dtype.size())
    }

    /// Values as `f32` (from f32 or f64; integers are rejected).
    pub fn to_f32(&self) -> Result<Vec<f32>, NpyError> {
        match self.dtype {
            Dtype::F32 => Ok(self
                .chunks()
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()),
            Dtype::F64 => Ok(self
                .chunks()
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
                .collect()),
            d => bad(format!("expected float32/float64, got {d:?}")),
        }
    }

    /// Values as `u32` indices (from i32, u32 or i64; negative or too large values are errors).
    pub fn to_u32(&self) -> Result<Vec<u32>, NpyError> {
        let mut out = Vec::with_capacity(self.raw.len() / self.dtype.size());
        for c in self.chunks() {
            let v: i64 = match self.dtype {
                Dtype::I32 => i32::from_le_bytes(c.try_into().unwrap()) as i64,
                Dtype::U32 => u32::from_le_bytes(c.try_into().unwrap()) as i64,
                Dtype::I64 => i64::from_le_bytes(c.try_into().unwrap()),
                d => return bad(format!("expected int32/uint32/int64, got {d:?}")),
            };
            match u32::try_from(v) {
                Ok(u) => out.push(u),
                Err(_) => return bad(format!("index {v} does not fit in u32")),
            }
        }
        Ok(out)
    }
}

pub fn read(path: &Path) -> Result<Npy, NpyError> {
    parse(&std::fs::read(path)?)
}

/// Bytes of a version 1.0 `.npy` holding `data` (row-major) with the given shape, as float32.
pub fn encode_f32(data: &[f32], shape: &[usize]) -> Vec<u8> {
    let dims = match shape {
        [x] => format!("({x},)"),
        s => format!(
            "({})",
            s.iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut h = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {dims}, }}");
    let pad = (64 - (10 + h.len() + 1) % 64) % 64;
    h.push_str(&" ".repeat(pad));
    h.push('\n');
    let mut out = Vec::with_capacity(10 + h.len() + data.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(h.len() as u16).to_le_bytes());
    out.extend_from_slice(h.as_bytes());
    for v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn write_f32(path: &Path, data: &[f32], shape: &[usize]) -> Result<(), NpyError> {
    std::fs::write(path, encode_f32(data, shape))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(descr: &str, shape: &str, payload: &[u8]) -> Vec<u8> {
        let mut h = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
        while (10 + h.len() + 1) % 64 != 0 {
            h.push(' ');
        }
        h.push('\n');
        let mut v = b"\x93NUMPY\x01\x00".to_vec();
        v.extend_from_slice(&(h.len() as u16).to_le_bytes());
        v.extend_from_slice(h.as_bytes());
        v.extend_from_slice(payload);
        v
    }

    #[test]
    fn f32_round_trip() {
        let d = [1.0f32, -2.5, 3.25, 0.0, f32::MAX, 1e-30];
        let b = encode_f32(&d, &[3, 2]);
        assert_eq!((b.len() - d.len() * 4) % 64, 0);
        let a = parse(&b).unwrap();
        assert_eq!(a.dims2().unwrap(), (3, 2));
        assert_eq!(a.dtype, Dtype::F32);
        assert_eq!(a.to_f32().unwrap(), d);
    }

    #[test]
    fn file_round_trip() {
        let p = std::env::temp_dir().join(format!("umapx_npy_{}.npy", std::process::id()));
        let d: Vec<f32> = (0..20).map(|i| i as f32 * 0.5).collect();
        write_f32(&p, &d, &[10, 2]).unwrap();
        let a = read(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        assert_eq!(a.shape, vec![10, 2]);
        assert_eq!(a.to_f32().unwrap(), d);
    }

    #[test]
    fn one_d_shape_has_trailing_comma() {
        let b = encode_f32(&[1.0, 2.0], &[2]);
        assert!(String::from_utf8_lossy(&b[10..]).contains("(2,)"));
        assert_eq!(parse(&b).unwrap().shape, vec![2]);
    }

    #[test]
    fn integer_dtypes() {
        let i32s: Vec<u8> = [0i32, 5, 7, 2]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            parse(&raw("<i4", "(2, 2)", &i32s))
                .unwrap()
                .to_u32()
                .unwrap(),
            vec![0, 5, 7, 2]
        );
        let u32s: Vec<u8> = [4_000_000_000u32, 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            parse(&raw("<u4", "(1, 2)", &u32s))
                .unwrap()
                .to_u32()
                .unwrap(),
            vec![4_000_000_000, 1]
        );
        let i64s: Vec<u8> = [3i64, 9].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(
            parse(&raw("<i8", "(1, 2)", &i64s))
                .unwrap()
                .to_u32()
                .unwrap(),
            vec![3, 9]
        );
        let neg: Vec<u8> = (-1i64).to_le_bytes().to_vec();
        assert!(parse(&raw("<i8", "(1, 1)", &neg))
            .unwrap()
            .to_u32()
            .is_err());
        let big: Vec<u8> = (1i64 << 33).to_le_bytes().to_vec();
        assert!(parse(&raw("<i8", "(1, 1)", &big))
            .unwrap()
            .to_u32()
            .is_err());
    }

    #[test]
    fn f64_converts_and_ints_rejected_as_float() {
        let b: Vec<u8> = [1.5f64, -2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            parse(&raw("<f8", "(2,)", &b)).unwrap().to_f32().unwrap(),
            vec![1.5, -2.0]
        );
        let i: Vec<u8> = 1i32.to_le_bytes().to_vec();
        assert!(parse(&raw("<i4", "(1,)", &i)).unwrap().to_f32().is_err());
    }

    #[test]
    fn rejects_bad_files() {
        assert!(parse(b"hello world, not npy").is_err());
        let b = raw("<f4", "(2, 2)", &[0u8; 12]);
        assert!(parse(&b).is_err(), "short payload");
        let mut f = raw("<f4", "(1, 1)", &[0u8; 4]);
        let s = String::from_utf8_lossy(&f).replace("False", "True ");
        f = s.into_bytes();
        assert!(parse(&f).is_err(), "fortran order");
        assert!(
            parse(&raw(">f4", "(1, 1)", &[0u8; 4])).is_err(),
            "big endian"
        );
        assert!(parse(&raw("<f4", "(3,)", &[0u8; 12]))
            .unwrap()
            .dims2()
            .is_err());
    }
}
