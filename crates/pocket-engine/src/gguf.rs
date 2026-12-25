use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::error::{PocketError, Result};
use crate::mmap::Mmap;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;

/// GGML tensor quantization / element data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    IQ1M = 29,
    BF16 = 30,
    Q2_0 = 42,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            15 => Ok(Self::Q8K),
            16 => Ok(Self::IQ2XXS),
            17 => Ok(Self::IQ2XS),
            18 => Ok(Self::IQ3XXS),
            19 => Ok(Self::IQ1S),
            20 => Ok(Self::IQ4NL),
            21 => Ok(Self::IQ3S),
            22 => Ok(Self::IQ2S),
            23 => Ok(Self::IQ4XS),
            29 => Ok(Self::IQ1M),
            30 => Ok(Self::BF16),
            42 => Ok(Self::Q2_0),
            other => Err(PocketError::UnsupportedQuant(format!("ggml_type={other}"))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Q2_0 => "Q2_0",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::IQ2XXS => "IQ2_XXS",
            Self::IQ2XS => "IQ2_XS",
            Self::IQ3XXS => "IQ3_XXS",
            Self::IQ1S => "IQ1_S",
            Self::IQ4NL => "IQ4_NL",
            Self::IQ2S => "IQ2_S",
            Self::IQ3S => "IQ3_S",
            Self::IQ4XS => "IQ4_XS",
            Self::IQ1M => "IQ1_M",
        }
    }

    /// Number of logical elements per quantization block.
    #[inline]
    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::IQ4NL => 32,
            Self::Q2_0 => 64,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::IQ2XXS
            | Self::IQ2XS
            | Self::IQ3XXS
            | Self::IQ1S
            | Self::IQ2S
            | Self::IQ3S
            | Self::IQ4XS
            | Self::IQ1M => 256,
        }
    }

    /// Encoded byte size per block.
    #[inline]
    pub const fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q2_0 => 18,   // 2 (f16 d) + 16 (64 x 2-bit)
            Self::Q4_0 => 18,   // 2 (f16 scale) + 16 (32 x 4-bit)
            Self::Q4_1 => 20,   // 2 (f16 d) + 2 (f16 m) + 16
            Self::Q5_0 => 22,   // 2 (f16 d) + 4 (qh) + 16 (qs)
            Self::Q5_1 => 24,   // 2 (f16 d) + 2 (f16 m) + 4 (qh) + 16 (qs)
            Self::Q8_0 => 34,   // 2 (f16 d) + 32 (i8)
            Self::Q8_1 => 36,   // 4 (f16 d + f16 s) + 32 (i8)
            Self::Q2K => 84,    // 16 (scales) + 64 (qs) + 2 (d) + 2 (dmin)
            Self::Q3K => 110,   // 32 (hmask) + 64 (qs) + 12 (scales) + 2 (d)
            Self::Q4K => 144,   // 2 (d) + 2 (dmin) + 12 (scales) + 128 (qs)
            Self::Q5K => 176,   // 2 (d) + 2 (dmin) + 12 (scales) + 32 (qh) + 128 (qs)
            Self::Q6K => 210,   // 128 (ql) + 64 (qh) + 16 (scales) + 2 (d)
            Self::Q8K => 292,   // 4 (f32 d) + 256 (i8 qs) + 32 (i16 bsums)
            Self::IQ2XXS => 66, // 2 (f16 d) + 64 (u16[32] qs)
            Self::IQ2XS => 74,  // 2 (f16 d) + 64 (u16[32] qs) + 8 (u8[8] scales)
            Self::IQ3XXS => 98, // 2 (f16 d) + 64 (qs) + 32 (scales_and_signs)
            Self::IQ1S => 50,   // 2 (f16 d) + 32 (qs) + 16 (u16[8] qh)
            Self::IQ4NL => 18,  // 2 (f16 d) + 16 (32 x 4-bit LUT)
            Self::IQ2S => 82,   // 2 (f16 d) + 64 (qs+signs) + 8 (qh) + 8 (scales)
            Self::IQ3S => 110,  // 2 (f16 d) + 64 (qs) + 8 (qh) + 32 (signs) + 4 (scales)
            Self::IQ4XS => 136, // 2 (f16 d) + 2 (u16 scales_h) + 4 (u8[4] scales_l) + 128 (qs)
            Self::IQ1M => 56,   // 32 (qs) + 16 (qh) + 8 (scales)
        }
    }

    /// Compute total encoded byte length for `n_elements`.
    #[inline]
    pub fn byte_size(self, n_elements: usize) -> Result<usize> {
        let bs = self.block_size();
        if n_elements % bs != 0 {
            return Err(PocketError::InvalidGguf(format!(
                "tensor elements {n_elements} not divisible by block size {bs} for {}",
                self.name()
            )));
        }
        Ok((n_elements / bs) * self.type_size())
    }
}

/// GGUF metadata value type tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgufValueType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufValueType {
    fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::Uint8),
            1 => Ok(Self::Int8),
            2 => Ok(Self::Uint16),
            3 => Ok(Self::Int16),
            4 => Ok(Self::Uint32),
            5 => Ok(Self::Int32),
            6 => Ok(Self::Float32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::Uint64),
            11 => Ok(Self::Int64),
            12 => Ok(Self::Float64),
            other => Err(PocketError::InvalidGguf(format!(
                "unknown GGUF metadata value type: {other}"
            ))),
        }
    }

    const fn fixed_byte_size(self) -> Option<usize> {
        match self {
            Self::Uint8 | Self::Int8 | Self::Bool => Some(1),
            Self::Uint16 | Self::Int16 => Some(2),
            Self::Uint32 | Self::Int32 | Self::Float32 => Some(4),
            Self::Uint64 | Self::Int64 | Self::Float64 => Some(8),
            Self::String | Self::Array => None,
        }
    }
}

/// Zero-copy metadata entry. Large strings and arrays store byte offsets into the mmap
/// instead of allocating hundreds of thousands of heap objects during file open.
#[derive(Debug, Clone)]
pub enum MetaValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
    /// Byte span `[offset..offset+len]` inside the mmap.
    StringSpan { offset: usize, len: usize },
    /// Contiguous primitive array inside the mmap (`count * elem_size` bytes starting at `offset`).
    PrimitiveArraySpan {
        elem_type: GgufValueType,
        count: usize,
        offset: usize,
    },
    /// Sequence of `count` length-prefixed UTF-8 strings starting at `offset`.
    StringArraySpan {
        count: usize,
        offset: usize,
        byte_len: usize,
    },
    /// Nested/rare array skipped in-place.
    NestedArraySpan {
        elem_type: GgufValueType,
        count: usize,
        offset: usize,
        byte_len: usize,
    },
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub n_dims: u32,
    /// GGML dimension order: `dims[0]` is innermost (columns / row length), `dims[1]` is rows.
    pub dims: [usize; 4],
    pub ggml_type: GgmlType,
    /// Byte offset from the start of the mmap (already includes `tensor_data_offset`).
    pub abs_offset: usize,
    /// Exact encoded byte length of this tensor.
    pub byte_len: usize,
}

impl TensorInfo {
    #[inline]
    pub fn n_elements(&self) -> usize {
        let mut n = 1usize;
        for i in 0..(self.n_dims as usize).min(4) {
            n = n.saturating_mul(self.dims[i]);
        }
        n
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.dims[0]
    }

    #[inline]
    pub fn nrows(&self) -> usize {
        if self.n_dims >= 2 {
            self.dims[1]
        } else {
            1
        }
    }
}

/// Summary metadata for fast model inspection & UI display.
#[derive(Debug, Clone, Serialize)]
pub struct GgufSummary {
    pub path: PathBuf,
    pub file_name: String,
    pub file_size_bytes: u64,
    pub gguf_version: u32,
    pub architecture: String,
    pub model_name: String,
    pub quantization: String,
    pub tensor_count: usize,
    pub parameter_count: u64,
    pub context_length: Option<usize>,
    pub embedding_length: Option<usize>,
    pub block_count: Option<usize>,
    pub head_count: Option<usize>,
    pub head_count_kv: Option<usize>,
    pub vocab_size: Option<usize>,
    pub load_time_ms: f64,
}

/// Zero-copy memory-mapped GGUF v2/v3 file.
pub struct GgufFile {
    path: PathBuf,
    _file: File,
    mmap: Mmap,
    pub version: u32,
    pub alignment: usize,
    pub tensor_data_offset: usize,
    pub load_duration: Duration,
    metadata: HashMap<String, MetaValue>,
    kv_raw_spans: Vec<(String, usize, usize)>,
    tensors: HashMap<String, TensorInfo>,
    tensor_order: Vec<String>,
}

impl GgufFile {
    /// Open and parse a GGUF file using zero-copy memory mapping.
    /// Does not copy tensor weights or large tokenizer arrays into heap RAM.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let start = Instant::now();
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)?;
        let mmap = Mmap::map_read_only(&file)?;

        let mut reader = Cursor::new(&mmap);
        let magic = reader.read_bytes(4)?;
        if magic != GGUF_MAGIC {
            return Err(PocketError::InvalidGguf(format!(
                "bad magic {:?}, expected b\"GGUF\"",
                magic
            )));
        }

        let version = reader.read_u32()?;
        if version != 2 && version != 3 {
            return Err(PocketError::InvalidGguf(format!(
                "unsupported GGUF version {version} (supported: 2, 3)"
            )));
        }

        let tensor_count = reader.read_u64()? as usize;
        let kv_count = reader.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(kv_count);
        let mut kv_raw_spans = Vec::with_capacity(kv_count);
        for _ in 0..kv_count {
            let entry_start = reader.pos;
            let key = reader.read_str()?.to_owned();
            let vtype = GgufValueType::from_u32(reader.read_u32()?)?;
            let val = read_meta_value(&mut reader, vtype)?;
            let entry_end = reader.pos;
            kv_raw_spans.push((key.clone(), entry_start, entry_end));
            metadata.insert(key, val);
        }

        let alignment = match metadata.get("general.alignment") {
            Some(MetaValue::Uint32(a)) if *a > 0 => *a as usize,
            Some(MetaValue::Uint64(a)) if *a > 0 => *a as usize,
            Some(MetaValue::Int32(a)) if *a > 0 => *a as usize,
            _ => GGUF_DEFAULT_ALIGNMENT,
        };

        // Parse tensor descriptor table (still before tensor_data_offset).
        let mut raw_tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = reader.read_str()?.to_owned();
            let n_dims = reader.read_u32()?;
            if n_dims == 0 || n_dims > 4 {
                return Err(PocketError::InvalidGguf(format!(
                    "tensor '{name}' has invalid n_dims={n_dims}"
                )));
            }
            let mut dims = [1usize; 4];
            for d in dims.iter_mut().take(n_dims as usize) {
                *d = reader.read_u64()? as usize;
            }
            let ggml_type = GgmlType::from_u32(reader.read_u32()?)?;
            let rel_offset = reader.read_u64()? as usize;
            raw_tensors.push((name, n_dims, dims, ggml_type, rel_offset));
        }

        let tensor_data_offset = align_up(reader.pos, alignment);
        let file_len = mmap.len();

        let mut tensors = HashMap::with_capacity(tensor_count);
        let mut tensor_order = Vec::with_capacity(tensor_count);
        for (name, n_dims, dims, ggml_type, rel_offset) in raw_tensors {
            let mut n_elem = 1usize;
            for &d in dims.iter().take(n_dims as usize) {
                n_elem = n_elem.checked_mul(d).ok_or_else(|| {
                    PocketError::InvalidGguf(format!("dimension overflow in tensor '{name}'"))
                })?;
            }
            let byte_len = ggml_type.byte_size(n_elem)?;
            let abs_offset = tensor_data_offset.checked_add(rel_offset).ok_or_else(|| {
                PocketError::InvalidGguf(format!("offset overflow in tensor '{name}'"))
            })?;
            let end = abs_offset.checked_add(byte_len).ok_or_else(|| {
                PocketError::InvalidGguf(format!("end offset overflow in tensor '{name}'"))
            })?;
            if end > file_len {
                return Err(PocketError::InvalidGguf(format!(
                    "tensor '{name}' exceeds file bounds ({end} > {file_len})"
                )));
            }
            tensor_order.push(name.clone());
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    n_dims,
                    dims,
                    ggml_type,
                    abs_offset,
                    byte_len,
                },
            );
        }

        let load_duration = start.elapsed();

        Ok(Self {
            path: path_buf,
            _file: file,
            mmap,
            version,
            alignment,
            tensor_data_offset,
            load_duration,
            metadata,
            kv_raw_spans,
            tensors,
            tensor_order,
        })
    }

    /// Issue OS page-cache prefetch hint on Unix (macOS / Linux / Android Termux)
    /// without blocking the initial load.
    pub fn advise_willneed(&self) {
        self.mmap.advise_willneed();
    }

    pub fn advise_random_range(&self, offset: usize, len: usize) {
        self.mmap.advise_random_range(offset, len);
    }

    pub fn advise_willneed_range(&self, offset: usize, len: usize) {
        self.mmap.advise_willneed_range(offset, len);
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_size(&self) -> u64 {
        self.mmap.len() as u64
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn tensor_names(&self) -> &[String] {
        &self.tensor_order
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    pub fn require_tensor(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| PocketError::MissingTensor(name.to_owned()))?;
        let data = &self.mmap[info.abs_offset..info.abs_offset + info.byte_len];
        Ok((info, data))
    }

    pub fn tensor_bytes(&self, info: &TensorInfo) -> &[u8] {
        &self.mmap[info.abs_offset..info.abs_offset + info.byte_len]
    }

    pub fn raw_bytes(&self) -> &[u8] {
        &self.mmap
    }

    #[inline]
    pub fn raw_slice(&self, offset: usize, len: usize) -> &[u8] {
        &self.mmap[offset..offset + len]
    }

    #[cfg(unix)]
    #[inline]
    pub fn raw_fd(&self) -> i32 {
        use std::os::unix::io::AsRawFd;
        self._file.as_raw_fd()
    }

    #[cfg(not(unix))]
    #[inline]
    pub fn raw_fd(&self) -> i32 {
        -1
    }

    #[inline]
    pub fn mmap_base(&self) -> usize {
        self.mmap.as_ptr() as usize
    }

    pub fn meta_keys(&self) -> impl Iterator<Item = &str> {
        self.metadata.keys().map(|s| s.as_str())
    }

    pub fn kv_raw_spans(&self) -> &[(String, usize, usize)] {
        &self.kv_raw_spans
    }

    pub fn meta_raw(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        match self.metadata.get(key)? {
            MetaValue::StringSpan { offset, len } => {
                std::str::from_utf8(&self.mmap[*offset..*offset + *len]).ok()
            }
            _ => None,
        }
    }

    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        match self.metadata.get(key)? {
            MetaValue::Uint8(v) => Some(*v as u64),
            MetaValue::Uint16(v) => Some(*v as u64),
            MetaValue::Uint32(v) => Some(*v as u64),
            MetaValue::Uint64(v) => Some(*v),
            MetaValue::Int32(v) if *v >= 0 => Some(*v as u64),
            MetaValue::Int64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn meta_usize(&self, key: &str) -> Option<usize> {
        self.meta_u64(key).map(|v| v as usize)
    }

    /// Read a scalar usize OR the first element of an integer array (e.g. `inkling2_loop.attention.head_count`).
    pub fn meta_usize_or_first(&self, key: &str) -> Option<usize> {
        if let Some(v) = self.meta_usize(key) {
            return Some(v);
        }
        self.meta_usize_array(key).and_then(|v| v.first().copied())
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        match self.metadata.get(key)? {
            MetaValue::Float32(v) => Some(*v),
            MetaValue::Float64(v) => Some(*v as f32),
            MetaValue::Uint32(v) => Some(*v as f32),
            MetaValue::Int32(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn meta_bool(&self, key: &str) -> Option<bool> {
        match self.metadata.get(key)? {
            MetaValue::Bool(v) => Some(*v),
            MetaValue::Uint8(v) => Some(*v != 0),
            _ => None,
        }
    }

    pub fn meta_bool_array(&self, key: &str) -> Option<Vec<bool>> {
        match self.metadata.get(key)? {
            MetaValue::PrimitiveArraySpan {
                elem_type: GgufValueType::Bool | GgufValueType::Uint8 | GgufValueType::Int8,
                count,
                offset,
            } => Some(
                self.mmap[*offset..*offset + *count]
                    .iter()
                    .map(|&b| b != 0)
                    .collect(),
            ),
            MetaValue::PrimitiveArraySpan {
                elem_type: GgufValueType::Int32 | GgufValueType::Uint32,
                count,
                offset,
            } => {
                let mut out = Vec::with_capacity(*count);
                for i in 0..*count {
                    let s = *offset + i * 4;
                    let v = u32::from_le_bytes(self.mmap[s..s + 4].try_into().ok()?);
                    out.push(v != 0);
                }
                Some(out)
            }
            _ => None,
        }
    }

    pub fn meta_usize_array(&self, key: &str) -> Option<Vec<usize>> {
        match self.metadata.get(key)? {
            MetaValue::PrimitiveArraySpan {
                elem_type: GgufValueType::Int32,
                count,
                offset,
            } => {
                let mut out = Vec::with_capacity(*count);
                for i in 0..*count {
                    let s = *offset + i * 4;
                    let v = i32::from_le_bytes(self.mmap[s..s + 4].try_into().ok()?);
                    out.push(v.max(0) as usize);
                }
                Some(out)
            }
            MetaValue::PrimitiveArraySpan {
                elem_type: GgufValueType::Uint32,
                count,
                offset,
            } => {
                let mut out = Vec::with_capacity(*count);
                for i in 0..*count {
                    let s = *offset + i * 4;
                    let v = u32::from_le_bytes(self.mmap[s..s + 4].try_into().ok()?);
                    out.push(v as usize);
                }
                Some(out)
            }
            _ => None,
        }
    }

    /// Zero-copy iterator over a GGUF string array (e.g., `tokenizer.ggml.tokens`).
    pub fn meta_string_array_iter<'a>(&'a self, key: &str) -> Option<GgufStringArrayIter<'a>> {
        match self.metadata.get(key)? {
            MetaValue::StringArraySpan {
                count,
                offset,
                byte_len,
            } => Some(GgufStringArrayIter {
                data: &self.mmap[*offset..*offset + *byte_len],
                pos: 0,
                remaining: *count,
            }),
            _ => None,
        }
    }

    pub fn meta_array_len(&self, key: &str) -> Option<usize> {
        match self.metadata.get(key)? {
            MetaValue::PrimitiveArraySpan { count, .. }
            | MetaValue::StringArraySpan { count, .. }
            | MetaValue::NestedArraySpan { count, .. } => Some(*count),
            _ => None,
        }
    }

    /// Read a primitive f32 array (e.g. `tokenizer.ggml.scores`).
    pub fn meta_f32_array(&self, key: &str) -> Option<Vec<f32>> {
        match self.metadata.get(key)? {
            MetaValue::PrimitiveArraySpan {
                elem_type: GgufValueType::Float32,
                count,
                offset,
            } => {
                let bytes = &self.mmap[*offset..*offset + count * 4];
                let mut out = Vec::with_capacity(*count);
                for chunk in bytes.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                Some(out)
            }
            _ => None,
        }
    }

    /// Read a primitive i32 array (e.g. `tokenizer.ggml.token_type`).
    pub fn meta_i32_array(&self, key: &str) -> Option<Vec<i32>> {
        match self.metadata.get(key)? {
            MetaValue::PrimitiveArraySpan {
                elem_type: GgufValueType::Int32,
                count,
                offset,
            } => {
                let bytes = &self.mmap[*offset..*offset + count * 4];
                let mut out = Vec::with_capacity(*count);
                for chunk in bytes.chunks_exact(4) {
                    out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                Some(out)
            }
            MetaValue::PrimitiveArraySpan {
                elem_type: GgufValueType::Uint32,
                count,
                offset,
            } => {
                let bytes = &self.mmap[*offset..*offset + count * 4];
                let mut out = Vec::with_capacity(*count);
                for chunk in bytes.chunks_exact(4) {
                    out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as i32);
                }
                Some(out)
            }
            _ => None,
        }
    }

    /// Produce a concise inspection summary without touching tensor weight pages.
    pub fn summary(&self) -> GgufSummary {
        let arch = self
            .meta_str("general.architecture")
            .unwrap_or("unknown")
            .to_owned();
        let file_name = self
            .path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.gguf")
            .to_owned();
        let model_name = self
            .meta_str("general.name")
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| file_name.clone());

        let parameter_count: u64 = self.tensors.values().map(|t| t.n_elements() as u64).sum();

        // Dominant quantization type (by byte weight, excluding 1D norms).
        let mut type_bytes: HashMap<GgmlType, usize> = HashMap::new();
        for t in self.tensors.values() {
            if t.n_dims >= 2 {
                *type_bytes.entry(t.ggml_type).or_insert(0) += t.byte_len;
            }
        }
        let dominant_quant = type_bytes
            .into_iter()
            .max_by_key(|&(_, b)| b)
            .map(|(ty, _)| ty.name().to_owned())
            .unwrap_or_else(|| {
                self.meta_u64("general.file_type")
                    .map(|ft| format!("FT{ft}"))
                    .unwrap_or_else(|| "VOCAB".to_owned())
            });

        let k = |suffix: &str| format!("{arch}.{suffix}");
        GgufSummary {
            path: self.path.clone(),
            file_name,
            file_size_bytes: self.file_size(),
            gguf_version: self.version,
            architecture: arch.clone(),
            model_name,
            quantization: dominant_quant,
            tensor_count: self.tensors.len(),
            parameter_count,
            context_length: self.meta_usize(&k("context_length")),
            embedding_length: self.meta_usize(&k("embedding_length")),
            block_count: self.meta_usize(&k("block_count")),
            head_count: self.meta_usize(&k("attention.head_count")),
            head_count_kv: self.meta_usize(&k("attention.head_count_kv")),
            vocab_size: self
                .meta_array_len("tokenizer.ggml.tokens")
                .or_else(|| self.meta_usize(&k("vocab_size"))),
            load_time_ms: self.load_duration.as_secs_f64() * 1000.0,
        }
    }
}

pub struct GgufStringArrayIter<'a> {
    data: &'a [u8],
    pos: usize,
    remaining: usize,
}

impl<'a> Iterator for GgufStringArrayIter<'a> {
    type Item = &'a [u8];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 || self.pos + 8 > self.data.len() {
            return None;
        }
        let len = u64::from_le_bytes(self.data[self.pos..self.pos + 8].try_into().ok()?) as usize;
        self.pos += 8;
        if self.pos + len > self.data.len() {
            self.remaining = 0;
            return None;
        }
        let slice = &self.data[self.pos..self.pos + len];
        self.pos += len;
        self.remaining -= 1;
        Some(slice)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<'a> ExactSizeIterator for GgufStringArrayIter<'a> {}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    #[inline]
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| PocketError::InvalidGguf("cursor overflow".into()))?;
        if end > self.buf.len() {
            return Err(PocketError::InvalidGguf(format!(
                "unexpected EOF at offset {} (needed {} bytes, file len {})",
                self.pos,
                n,
                self.buf.len()
            )));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn skip(&mut self, n: usize) -> Result<()> {
        let _ = self.read_bytes(n)?;
        Ok(())
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    #[inline]
    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_bytes(1)?[0] as i8)
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    fn read_i16(&mut self) -> Result<i16> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_i32(&mut self) -> Result<i32> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_i64(&mut self) -> Result<i64> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    #[inline]
    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    #[inline]
    fn read_str(&mut self) -> Result<&'a str> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        std::str::from_utf8(bytes)
            .map_err(|e| PocketError::InvalidGguf(format!("invalid UTF-8 string: {e}")))
    }
}

fn read_meta_value(reader: &mut Cursor<'_>, vtype: GgufValueType) -> Result<MetaValue> {
    match vtype {
        GgufValueType::Uint8 => Ok(MetaValue::Uint8(reader.read_u8()?)),
        GgufValueType::Int8 => Ok(MetaValue::Int8(reader.read_i8()?)),
        GgufValueType::Uint16 => Ok(MetaValue::Uint16(reader.read_u16()?)),
        GgufValueType::Int16 => Ok(MetaValue::Int16(reader.read_i16()?)),
        GgufValueType::Uint32 => Ok(MetaValue::Uint32(reader.read_u32()?)),
        GgufValueType::Int32 => Ok(MetaValue::Int32(reader.read_i32()?)),
        GgufValueType::Float32 => Ok(MetaValue::Float32(reader.read_f32()?)),
        GgufValueType::Bool => Ok(MetaValue::Bool(reader.read_u8()? != 0)),
        GgufValueType::Uint64 => Ok(MetaValue::Uint64(reader.read_u64()?)),
        GgufValueType::Int64 => Ok(MetaValue::Int64(reader.read_i64()?)),
        GgufValueType::Float64 => Ok(MetaValue::Float64(reader.read_f64()?)),
        GgufValueType::String => {
            let len = reader.read_u64()? as usize;
            let offset = reader.pos;
            reader.skip(len)?;
            Ok(MetaValue::StringSpan { offset, len })
        }
        GgufValueType::Array => {
            let elem_type = GgufValueType::from_u32(reader.read_u32()?)?;
            let count = reader.read_u64()? as usize;
            let offset = reader.pos;
            if let Some(elem_size) = elem_type.fixed_byte_size() {
                let total = count
                    .checked_mul(elem_size)
                    .ok_or_else(|| PocketError::InvalidGguf("array size overflow".into()))?;
                reader.skip(total)?;
                Ok(MetaValue::PrimitiveArraySpan {
                    elem_type,
                    count,
                    offset,
                })
            } else if elem_type == GgufValueType::String {
                for _ in 0..count {
                    let slen = reader.read_u64()? as usize;
                    reader.skip(slen)?;
                }
                let byte_len = reader.pos - offset;
                Ok(MetaValue::StringArraySpan {
                    count,
                    offset,
                    byte_len,
                })
            } else {
                for _ in 0..count {
                    let _ = read_meta_value(reader, elem_type)?;
                }
                let byte_len = reader.pos - offset;
                Ok(MetaValue::NestedArraySpan {
                    elem_type,
                    count,
                    offset,
                    byte_len,
                })
            }
        }
    }
}

#[inline]
pub fn align_up(offset: usize, alignment: usize) -> usize {
    let rem = offset % alignment;
    if rem == 0 {
        offset
    } else {
        offset + (alignment - rem)
    }
}

/// Minimal GGUF v3 writer used for unit/integration tests and built-in synthetic benchmarking.
pub struct GgufWriter {
    kv: Vec<(String, WriterMeta)>,
    tensors: Vec<WriterTensor>,
    alignment: usize,
}

pub enum WriterMeta {
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    StrArray(Vec<String>),
    F32Array(Vec<f32>),
    I32Array(Vec<i32>),
}

struct WriterTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    data: Vec<u8>,
}

impl Default for GgufWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufWriter {
    pub fn new() -> Self {
        Self {
            kv: Vec::new(),
            tensors: Vec::new(),
            alignment: GGUF_DEFAULT_ALIGNMENT,
        }
    }

    pub fn add_meta(&mut self, key: impl Into<String>, value: WriterMeta) {
        self.kv.push((key.into(), value));
    }

    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dims: &[usize],
        ggml_type: GgmlType,
        data: Vec<u8>,
    ) {
        self.tensors.push(WriterTensor {
            name: name.into(),
            dims: dims.iter().map(|&d| d as u64).collect(),
            ggml_type,
            data,
        });
    }

    pub fn write_to_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());

        for (key, val) in &self.kv {
            write_str(&mut out, key);
            match val {
                WriterMeta::U32(v) => {
                    out.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                }
                WriterMeta::I32(v) => {
                    out.extend_from_slice(&(GgufValueType::Int32 as u32).to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                }
                WriterMeta::F32(v) => {
                    out.extend_from_slice(&(GgufValueType::Float32 as u32).to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                }
                WriterMeta::Bool(v) => {
                    out.extend_from_slice(&(GgufValueType::Bool as u32).to_le_bytes());
                    out.push(u8::from(*v));
                }
                WriterMeta::Str(s) => {
                    out.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
                    write_str(&mut out, s);
                }
                WriterMeta::StrArray(arr) => {
                    out.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
                    out.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for s in arr {
                        write_str(&mut out, s);
                    }
                }
                WriterMeta::F32Array(arr) => {
                    out.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
                    out.extend_from_slice(&(GgufValueType::Float32 as u32).to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for v in arr {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                WriterMeta::I32Array(arr) => {
                    out.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
                    out.extend_from_slice(&(GgufValueType::Int32 as u32).to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for v in arr {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }

        // Compute relative tensor offsets (each aligned to self.alignment).
        let mut rel_offsets = Vec::with_capacity(self.tensors.len());
        let mut cursor = 0usize;
        for t in &self.tensors {
            cursor = align_up(cursor, self.alignment);
            rel_offsets.push(cursor as u64);
            cursor += t.data.len();
        }

        for (t, &rel_off) in self.tensors.iter().zip(rel_offsets.iter()) {
            write_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&(t.ggml_type as u32).to_le_bytes());
            out.extend_from_slice(&rel_off.to_le_bytes());
        }

        // Pad to tensor_data_offset.
        let data_start = align_up(out.len(), self.alignment);
        out.resize(data_start, 0);

        for (t, &rel_off) in self.tensors.iter().zip(rel_offsets.iter()) {
            let target = data_start + rel_off as usize;
            if out.len() < target {
                out.resize(target, 0);
            }
            out.extend_from_slice(&t.data);
        }

        let mut file = File::create(path)?;
        file.write_all(&out)?;
        file.flush()?;
        Ok(())
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}
