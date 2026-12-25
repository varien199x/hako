use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub max_tokens: usize,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            max_tokens: 512,
            seed: 0x506F_636B_6574_5253,
        }
    }
}

/// Fast deterministic SplitMix64 -> Xoshiro256++ PRNG (zero extra deps).
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn from_seed(mut seed: u64) -> Self {
        let mut s = [0u64; 4];
        for slot in &mut s {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *slot = z ^ (z >> 31);
        }
        Self { s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

pub struct Sampler {
    rng: Rng,
    candidates: Vec<(u32, f32)>,
}

impl Sampler {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: Rng::from_seed(seed),
            candidates: Vec::new(),
        }
    }

    pub fn reseed(&mut self, seed: u64) {
        self.rng = Rng::from_seed(seed);
    }

    /// Sample next token ID in-place from `logits`, applying repetition penalty, temperature,
    /// min-p, top-k, and top-p (nucleus) filtering.
    pub fn sample(&mut self, logits: &mut [f32], history: &[u32], params: &SamplingParams) -> u32 {
        // 1. Repetition penalty on unique tokens in recent window (applied at most once per token ID)
        if params.repeat_penalty != 1.0 && params.repeat_last_n > 0 && !history.is_empty() {
            let start = history.len().saturating_sub(params.repeat_last_n);
            let win = &history[start..];
            for (i, &tok) in win.iter().enumerate() {
                if win[..i].contains(&tok) {
                    continue;
                }
                if let Some(l) = logits.get_mut(tok as usize) {
                    if *l > 0.0 {
                        *l /= params.repeat_penalty;
                    } else {
                        *l *= params.repeat_penalty;
                    }
                }
            }
        }

        // 2. Greedy fast path
        if params.temperature <= 1e-5 {
            return argmax(logits);
        }

        // 3. Temperature + softmax max
        let inv_temp = 1.0 / params.temperature;
        let mut max_logit = f32::NEG_INFINITY;
        for &l in logits.iter() {
            let v = l * inv_temp;
            if v > max_logit {
                max_logit = v;
            }
        }

        // Gather candidates (pre-filter tiny tail for speed on 128k+ vocabs)
        self.candidates.clear();
        let min_p_log_cutoff = if params.min_p > 0.0 && params.min_p < 1.0 {
            max_logit + params.min_p.ln()
        } else {
            f32::NEG_INFINITY
        };

        for (idx, &l) in logits.iter().enumerate() {
            let scaled = l * inv_temp;
            if scaled >= min_p_log_cutoff {
                self.candidates.push((idx as u32, scaled));
            }
        }

        if self.candidates.is_empty() {
            return argmax(logits);
        }

        // 4. Top-K partial sort
        let k = if params.top_k > 0 && params.top_k < self.candidates.len() {
            params.top_k
        } else {
            self.candidates.len()
        };

        if k < self.candidates.len() {
            self.candidates
                .select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
            self.candidates.truncate(k);
        }
        self.candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        // 5. Convert to probabilities & apply Top-P nucleus cutoff
        let top_max = self.candidates[0].1;
        let mut sum_p = 0.0f32;
        for (_, score) in &mut self.candidates {
            *score = (*score - top_max).exp();
            sum_p += *score;
        }
        let inv_sum = 1.0 / sum_p.max(1e-12);
        let mut cum = 0.0f32;
        let mut keep = self.candidates.len();
        if params.top_p > 0.0 && params.top_p < 1.0 {
            for (i, (_, p)) in self.candidates.iter_mut().enumerate() {
                *p *= inv_sum;
                cum += *p;
                if cum >= params.top_p {
                    keep = i + 1;
                    break;
                }
            }
        } else {
            for (_, p) in &mut self.candidates {
                *p *= inv_sum;
            }
        }
        self.candidates.truncate(keep.max(1));

        // 6. Categorical draw
        let total: f32 = self.candidates.iter().map(|(_, p)| *p).sum();
        let mut r = self.rng.next_f32() * total;
        for &(id, p) in &self.candidates {
            r -= p;
            if r <= 0.0 {
                return id;
            }
        }
        self.candidates[0].0
    }
}

#[inline]
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}
