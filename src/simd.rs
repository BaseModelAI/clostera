#![allow(unsafe_op_in_unsafe_fn)]

use std::{env, sync::OnceLock};

#[derive(Clone, Copy, Debug)]
pub enum DistanceKernel {
    Scalar,
    Simd4,
    Simd8,
    Simd16,
    Simd32,
    Simd64,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512_16,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512_32,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512_64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimdPreference {
    Auto,
    Scalar,
    Avx2,
    Avx512,
    Neon,
}

impl SimdPreference {
    fn from_env() -> Self {
        match env::var("CLOSTERA_SIMD")
            .unwrap_or_else(|_| "auto".to_owned())
            .to_ascii_lowercase()
            .replace('-', "")
            .replace('_', "")
            .as_str()
        {
            "scalar" | "none" | "off" => Self::Scalar,
            "avx2" => Self::Avx2,
            "avx512" => Self::Avx512,
            "neon" => Self::Neon,
            _ => Self::Auto,
        }
    }
}

fn simd_preference() -> SimdPreference {
    static PREFERENCE: OnceLock<SimdPreference> = OnceLock::new();
    *PREFERENCE.get_or_init(SimdPreference::from_env)
}

impl DistanceKernel {
    pub fn for_subdim(subdim: usize) -> Self {
        if simd_preference() == SimdPreference::Scalar {
            return Self::Scalar;
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let preference = simd_preference();
            if matches!(preference, SimdPreference::Auto | SimdPreference::Avx512)
                && std::arch::is_x86_feature_detected!("avx512f")
            {
                return match subdim {
                    16 => Self::Avx512_16,
                    32 => Self::Avx512_32,
                    64 => Self::Avx512_64,
                    8 if std::arch::is_x86_feature_detected!("avx2") => Self::Simd8,
                    4 if std::arch::is_x86_feature_detected!("sse") => Self::Simd4,
                    _ => Self::Scalar,
                };
            }
            if matches!(
                preference,
                SimdPreference::Auto | SimdPreference::Avx2 | SimdPreference::Avx512
            ) && std::arch::is_x86_feature_detected!("avx2")
            {
                return match subdim {
                    8 => Self::Simd8,
                    16 => Self::Simd16,
                    32 => Self::Simd32,
                    64 => Self::Simd64,
                    _ => {
                        if std::arch::is_x86_feature_detected!("sse") && subdim == 4 {
                            Self::Simd4
                        } else {
                            Self::Scalar
                        }
                    }
                };
            }
            if std::arch::is_x86_feature_detected!("sse") && subdim == 4 {
                return Self::Simd4;
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if matches!(
                simd_preference(),
                SimdPreference::Auto | SimdPreference::Neon
            ) {
                match subdim {
                    4 => Self::Simd4,
                    8 => Self::Simd8,
                    16 => Self::Simd16,
                    32 => Self::Simd32,
                    64 => Self::Simd64,
                    _ => Self::Scalar,
                }
            } else {
                Self::Scalar
            }
        }

        #[cfg(not(target_arch = "aarch64"))]
        Self::Scalar
    }

    #[inline]
    pub fn distance(self, left: &[f32], right: &[f32]) -> f32 {
        match self {
            Self::Scalar => scalar_distance(left, right),
            Self::Simd4 => simd4_distance(left, right),
            Self::Simd8 => simd8_distance(left, right),
            Self::Simd16 => simd16_distance(left, right),
            Self::Simd32 => simd32_distance(left, right),
            Self::Simd64 => simd64_distance(left, right),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx512_16 => unsafe { simd16_distance_avx512_impl(left, right) },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx512_32 => unsafe { simd32_distance_avx512_impl(left, right) },
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            Self::Avx512_64 => unsafe { simd64_distance_avx512_impl(left, right) },
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
enum SliceKernel {
    Scalar,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

fn selected_slice_kernel() -> SliceKernel {
    static KERNEL: OnceLock<SliceKernel> = OnceLock::new();
    *KERNEL.get_or_init(|| {
        let preference = simd_preference();
        if preference == SimdPreference::Scalar {
            return SliceKernel::Scalar;
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if matches!(preference, SimdPreference::Auto | SimdPreference::Avx512)
                && std::arch::is_x86_feature_detected!("avx512f")
            {
                return SliceKernel::Avx512;
            }
            if matches!(
                preference,
                SimdPreference::Auto | SimdPreference::Avx2 | SimdPreference::Avx512
            ) && std::arch::is_x86_feature_detected!("avx2")
            {
                return SliceKernel::Avx2;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if matches!(preference, SimdPreference::Auto | SimdPreference::Neon) {
                SliceKernel::Neon
            } else {
                SliceKernel::Scalar
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            SliceKernel::Scalar
        }
    })
}

#[cfg_attr(not(feature = "python"), allow(dead_code))]
pub(crate) fn simd_runtime_label() -> &'static str {
    match selected_slice_kernel() {
        SliceKernel::Scalar => "scalar",
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SliceKernel::Avx2 => "avx2",
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SliceKernel::Avx512 => "avx512",
        #[cfg(target_arch = "aarch64")]
        SliceKernel::Neon => "neon",
    }
}

#[inline]
pub fn scaled_add_assign(dst: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(dst.len(), src.len());
    match selected_slice_kernel() {
        SliceKernel::Scalar => scaled_add_assign_scalar(dst, src, scale),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SliceKernel::Avx2 => unsafe { scaled_add_assign_avx2(dst, src, scale) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SliceKernel::Avx512 => unsafe { scaled_add_assign_avx512(dst, src, scale) },
        #[cfg(target_arch = "aarch64")]
        SliceKernel::Neon => unsafe { scaled_add_assign_neon(dst, src, scale) },
    }
}

#[inline]
pub fn add_assign(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    match selected_slice_kernel() {
        SliceKernel::Scalar => add_assign_scalar(dst, src),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SliceKernel::Avx2 => unsafe { add_assign_avx2(dst, src) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SliceKernel::Avx512 => unsafe { add_assign_avx512(dst, src) },
        #[cfg(target_arch = "aarch64")]
        SliceKernel::Neon => unsafe { add_assign_neon(dst, src) },
    }
}

#[inline]
pub fn argmin_f32(values: &[f32]) -> (usize, f32) {
    match selected_slice_kernel() {
        SliceKernel::Scalar => argmin_scalar(values),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SliceKernel::Avx2 => unsafe { argmin_avx2(values) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SliceKernel::Avx512 => unsafe { argmin_avx512(values) },
        #[cfg(target_arch = "aarch64")]
        SliceKernel::Neon => unsafe { argmin_neon(values) },
    }
}

#[inline]
pub fn select_lookup_min(
    code_row: &[u8],
    lookup_tables: &[f32],
    codebook_size: usize,
    k: usize,
) -> (usize, f32) {
    match selected_slice_kernel() {
        SliceKernel::Scalar => select_lookup_min_scalar(code_row, lookup_tables, codebook_size, k),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SliceKernel::Avx2 => unsafe {
            select_lookup_min_avx2(code_row, lookup_tables, codebook_size, k)
        },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SliceKernel::Avx512 => unsafe {
            select_lookup_min_avx512(code_row, lookup_tables, codebook_size, k)
        },
        #[cfg(target_arch = "aarch64")]
        SliceKernel::Neon => unsafe {
            select_lookup_min_neon(code_row, lookup_tables, codebook_size, k)
        },
    }
}

#[inline]
fn scalar_distance(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right.iter())
        .map(|(lhs, rhs)| {
            let diff = lhs - rhs;
            diff * diff
        })
        .sum()
}

#[inline]
fn scaled_add_assign_scalar(dst: &mut [f32], src: &[f32], scale: f32) {
    for (dst_value, src_value) in dst.iter_mut().zip(src.iter()) {
        *dst_value += *src_value * scale;
    }
}

#[inline]
fn add_assign_scalar(dst: &mut [f32], src: &[f32]) {
    for (dst_value, src_value) in dst.iter_mut().zip(src.iter()) {
        *dst_value += *src_value;
    }
}

#[inline]
fn argmin_scalar(values: &[f32]) -> (usize, f32) {
    let mut best_index = 0usize;
    let mut best_value = f32::INFINITY;
    for (index, &value) in values.iter().enumerate() {
        if value < best_value {
            best_index = index;
            best_value = value;
        }
    }
    (best_index, best_value)
}

#[inline]
fn select_lookup_min_scalar(
    code_row: &[u8],
    lookup_tables: &[f32],
    codebook_size: usize,
    k: usize,
) -> (usize, f32) {
    let mut best_index = 0usize;
    let mut best_value = f32::INFINITY;
    for cluster in 0..k {
        let mut distance = lookup_tables[(code_row[0] as usize) * k + cluster];
        for subspace in 1..code_row.len() {
            let row_offset = (subspace * codebook_size + code_row[subspace] as usize) * k;
            distance += lookup_tables[row_offset + cluster];
        }
        if distance < best_value {
            best_index = cluster;
            best_value = distance;
        }
    }
    (best_index, best_value)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn simd4_distance(left: &[f32], right: &[f32]) -> f32 {
    unsafe { simd4_distance_impl(left, right) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn simd4_distance(left: &[f32], right: &[f32]) -> f32 {
    unsafe { neon_distance_impl::<1>(left, right) }
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn simd4_distance(left: &[f32], right: &[f32]) -> f32 {
    scalar_distance(left, right)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse")]
unsafe fn simd4_distance_impl(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let lhs = _mm_loadu_ps(left.as_ptr());
    let rhs = _mm_loadu_ps(right.as_ptr());
    let diff = _mm_sub_ps(lhs, rhs);
    let sq = _mm_mul_ps(diff, diff);
    let hi = _mm_movehl_ps(sq, sq);
    let sum = _mm_add_ps(sq, hi);
    let shuffled = _mm_shuffle_ps(sum, sum, 0b01_01_01_01);
    _mm_cvtss_f32(_mm_add_ss(sum, shuffled))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn simd8_distance(left: &[f32], right: &[f32]) -> f32 {
    unsafe { simd8_distance_impl(left, right) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn simd8_distance(left: &[f32], right: &[f32]) -> f32 {
    unsafe { neon_distance_impl::<2>(left, right) }
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn simd8_distance(left: &[f32], right: &[f32]) -> f32 {
    scalar_distance(left, right)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn simd16_distance(left: &[f32], right: &[f32]) -> f32 {
    unsafe { simd16_distance_impl(left, right) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn simd16_distance(left: &[f32], right: &[f32]) -> f32 {
    unsafe { neon_distance_impl::<4>(left, right) }
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn simd16_distance(left: &[f32], right: &[f32]) -> f32 {
    scalar_distance(left, right)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn simd32_distance(left: &[f32], right: &[f32]) -> f32 {
    unsafe { simd32_distance_impl(left, right) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn simd32_distance(left: &[f32], right: &[f32]) -> f32 {
    unsafe { neon_distance_impl::<8>(left, right) }
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn simd32_distance(left: &[f32], right: &[f32]) -> f32 {
    scalar_distance(left, right)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
fn simd64_distance(left: &[f32], right: &[f32]) -> f32 {
    unsafe { simd64_distance_impl(left, right) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn simd64_distance(left: &[f32], right: &[f32]) -> f32 {
    unsafe { neon_distance_impl::<16>(left, right) }
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn simd64_distance(left: &[f32], right: &[f32]) -> f32 {
    scalar_distance(left, right)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn simd8_distance_impl(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    reduce_sum_256(diff_square_256(
        _mm256_loadu_ps(left.as_ptr()),
        _mm256_loadu_ps(right.as_ptr()),
    ))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn simd16_distance_impl(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let acc0 = diff_square_256(
        _mm256_loadu_ps(left.as_ptr()),
        _mm256_loadu_ps(right.as_ptr()),
    );
    let acc1 = diff_square_256(
        _mm256_loadu_ps(left.as_ptr().add(8)),
        _mm256_loadu_ps(right.as_ptr().add(8)),
    );
    reduce_sum_256(_mm256_add_ps(acc0, acc1))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn simd32_distance_impl(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    for offset in [0usize, 8, 16, 24] {
        acc = _mm256_add_ps(
            acc,
            diff_square_256(
                _mm256_loadu_ps(left.as_ptr().add(offset)),
                _mm256_loadu_ps(right.as_ptr().add(offset)),
            ),
        );
    }
    reduce_sum_256(acc)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn simd64_distance_impl(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    for offset in [0usize, 8, 16, 24, 32, 40, 48, 56] {
        acc = _mm256_add_ps(
            acc,
            diff_square_256(
                _mm256_loadu_ps(left.as_ptr().add(offset)),
                _mm256_loadu_ps(right.as_ptr().add(offset)),
            ),
        );
    }
    reduce_sum_256(acc)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn diff_square_256(
    left: std::arch::x86_64::__m256,
    right: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let diff = _mm256_sub_ps(left, right);
    _mm256_mul_ps(diff, diff)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn reduce_sum_256(vector: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let low = _mm256_castps256_ps128(vector);
    let high = _mm256_extractf128_ps(vector, 1);
    let sum = _mm_add_ps(low, high);
    let shuf = _mm_movehdup_ps(sum);
    let sums = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn simd16_distance_avx512_impl(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    reduce_sum_512(diff_square_512(
        _mm512_loadu_ps(left.as_ptr()),
        _mm512_loadu_ps(right.as_ptr()),
    ))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn simd32_distance_avx512_impl(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm512_setzero_ps();
    for offset in [0usize, 16] {
        acc = _mm512_add_ps(
            acc,
            diff_square_512(
                _mm512_loadu_ps(left.as_ptr().add(offset)),
                _mm512_loadu_ps(right.as_ptr().add(offset)),
            ),
        );
    }
    reduce_sum_512(acc)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn simd64_distance_avx512_impl(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm512_setzero_ps();
    for offset in [0usize, 16, 32, 48] {
        acc = _mm512_add_ps(
            acc,
            diff_square_512(
                _mm512_loadu_ps(left.as_ptr().add(offset)),
                _mm512_loadu_ps(right.as_ptr().add(offset)),
            ),
        );
    }
    reduce_sum_512(acc)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn diff_square_512(
    left: std::arch::x86_64::__m512,
    right: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let diff = _mm512_sub_ps(left, right);
    _mm512_mul_ps(diff, diff)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn reduce_sum_512(vector: std::arch::x86_64::__m512) -> f32 {
    use std::arch::x86_64::*;
    let mut lanes = [0f32; 16];
    _mm512_storeu_ps(lanes.as_mut_ptr(), vector);
    lanes.into_iter().sum()
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn scaled_add_assign_avx2(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::*;

    let width = 8usize;
    let scale_vec = _mm256_set1_ps(scale);
    let vectorized = dst.len() / width * width;
    for offset in (0..vectorized).step_by(width) {
        let lhs = _mm256_loadu_ps(dst.as_ptr().add(offset));
        let rhs = _mm256_loadu_ps(src.as_ptr().add(offset));
        let scaled = _mm256_mul_ps(rhs, scale_vec);
        _mm256_storeu_ps(dst.as_mut_ptr().add(offset), _mm256_add_ps(lhs, scaled));
    }
    for offset in vectorized..dst.len() {
        *dst.get_unchecked_mut(offset) += *src.get_unchecked(offset) * scale;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn add_assign_avx2(dst: &mut [f32], src: &[f32]) {
    use std::arch::x86_64::*;

    let width = 8usize;
    let vectorized = dst.len() / width * width;
    for offset in (0..vectorized).step_by(width) {
        let lhs = _mm256_loadu_ps(dst.as_ptr().add(offset));
        let rhs = _mm256_loadu_ps(src.as_ptr().add(offset));
        _mm256_storeu_ps(dst.as_mut_ptr().add(offset), _mm256_add_ps(lhs, rhs));
    }
    for offset in vectorized..dst.len() {
        *dst.get_unchecked_mut(offset) += *src.get_unchecked(offset);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn scaled_add_assign_avx512(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::*;

    let width = 16usize;
    let scale_vec = _mm512_set1_ps(scale);
    let vectorized = dst.len() / width * width;
    for offset in (0..vectorized).step_by(width) {
        let lhs = _mm512_loadu_ps(dst.as_ptr().add(offset));
        let rhs = _mm512_loadu_ps(src.as_ptr().add(offset));
        let scaled = _mm512_mul_ps(rhs, scale_vec);
        _mm512_storeu_ps(dst.as_mut_ptr().add(offset), _mm512_add_ps(lhs, scaled));
    }
    for offset in vectorized..dst.len() {
        *dst.get_unchecked_mut(offset) += *src.get_unchecked(offset) * scale;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn add_assign_avx512(dst: &mut [f32], src: &[f32]) {
    use std::arch::x86_64::*;

    let width = 16usize;
    let vectorized = dst.len() / width * width;
    for offset in (0..vectorized).step_by(width) {
        let lhs = _mm512_loadu_ps(dst.as_ptr().add(offset));
        let rhs = _mm512_loadu_ps(src.as_ptr().add(offset));
        _mm512_storeu_ps(dst.as_mut_ptr().add(offset), _mm512_add_ps(lhs, rhs));
    }
    for offset in vectorized..dst.len() {
        *dst.get_unchecked_mut(offset) += *src.get_unchecked(offset);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn argmin_avx2(values: &[f32]) -> (usize, f32) {
    use std::arch::x86_64::*;

    if values.is_empty() {
        return (0, f32::INFINITY);
    }

    let width = 8usize;
    let vectorized = values.len() / width * width;
    let mut min_vec = _mm256_set1_ps(f32::INFINITY);
    for offset in (0..vectorized).step_by(width) {
        let current = _mm256_loadu_ps(values.as_ptr().add(offset));
        min_vec = _mm256_min_ps(min_vec, current);
    }

    let mut lanes = [0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), min_vec);
    let mut best_value = lanes.into_iter().fold(f32::INFINITY, f32::min);
    for &value in &values[vectorized..] {
        best_value = best_value.min(value);
    }

    let best_index = values
        .iter()
        .position(|&value| value == best_value)
        .unwrap_or(0);
    (best_index, best_value)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn argmin_avx512(values: &[f32]) -> (usize, f32) {
    use std::arch::x86_64::*;

    if values.is_empty() {
        return (0, f32::INFINITY);
    }

    let width = 16usize;
    let vectorized = values.len() / width * width;
    let mut min_vec = _mm512_set1_ps(f32::INFINITY);
    for offset in (0..vectorized).step_by(width) {
        let current = _mm512_loadu_ps(values.as_ptr().add(offset));
        min_vec = _mm512_min_ps(min_vec, current);
    }

    let mut lanes = [0f32; 16];
    _mm512_storeu_ps(lanes.as_mut_ptr(), min_vec);
    let mut best_value = lanes.into_iter().fold(f32::INFINITY, f32::min);
    for &value in &values[vectorized..] {
        best_value = best_value.min(value);
    }

    let best_index = values
        .iter()
        .position(|&value| value == best_value)
        .unwrap_or(0);
    (best_index, best_value)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn select_lookup_min_avx2(
    code_row: &[u8],
    lookup_tables: &[f32],
    codebook_size: usize,
    k: usize,
) -> (usize, f32) {
    use std::arch::x86_64::*;

    if k == 0 {
        return (0, f32::INFINITY);
    }

    let width = 8usize;
    let vectorized = k / width * width;
    let mut best_index = 0usize;
    let mut best_value = f32::INFINITY;

    for cluster in (0..vectorized).step_by(width) {
        let first_offset = (code_row[0] as usize) * k + cluster;
        let mut acc = _mm256_loadu_ps(lookup_tables.as_ptr().add(first_offset));
        for subspace in 1..code_row.len() {
            let row_offset = (subspace * codebook_size + code_row[subspace] as usize) * k + cluster;
            let values = _mm256_loadu_ps(lookup_tables.as_ptr().add(row_offset));
            acc = _mm256_add_ps(acc, values);
        }
        let mut lanes = [0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
        for (lane, &value) in lanes.iter().enumerate() {
            if value < best_value {
                best_value = value;
                best_index = cluster + lane;
            }
        }
    }

    for cluster in vectorized..k {
        let mut distance = lookup_tables[(code_row[0] as usize) * k + cluster];
        for subspace in 1..code_row.len() {
            let row_offset = (subspace * codebook_size + code_row[subspace] as usize) * k;
            distance += lookup_tables[row_offset + cluster];
        }
        if distance < best_value {
            best_value = distance;
            best_index = cluster;
        }
    }

    (best_index, best_value)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn select_lookup_min_avx512(
    code_row: &[u8],
    lookup_tables: &[f32],
    codebook_size: usize,
    k: usize,
) -> (usize, f32) {
    use std::arch::x86_64::*;

    if k == 0 {
        return (0, f32::INFINITY);
    }

    let width = 16usize;
    let vectorized = k / width * width;
    let mut best_index = 0usize;
    let mut best_value = f32::INFINITY;

    for cluster in (0..vectorized).step_by(width) {
        let first_offset = (code_row[0] as usize) * k + cluster;
        let mut acc = _mm512_loadu_ps(lookup_tables.as_ptr().add(first_offset));
        for subspace in 1..code_row.len() {
            let row_offset = (subspace * codebook_size + code_row[subspace] as usize) * k + cluster;
            let values = _mm512_loadu_ps(lookup_tables.as_ptr().add(row_offset));
            acc = _mm512_add_ps(acc, values);
        }
        let mut lanes = [0f32; 16];
        _mm512_storeu_ps(lanes.as_mut_ptr(), acc);
        for (lane, &value) in lanes.iter().enumerate() {
            if value < best_value {
                best_value = value;
                best_index = cluster + lane;
            }
        }
    }

    for cluster in vectorized..k {
        let mut distance = lookup_tables[(code_row[0] as usize) * k + cluster];
        for subspace in 1..code_row.len() {
            let row_offset = (subspace * codebook_size + code_row[subspace] as usize) * k;
            distance += lookup_tables[row_offset + cluster];
        }
        if distance < best_value {
            best_value = distance;
            best_index = cluster;
        }
    }

    (best_index, best_value)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_distance_impl<const CHUNKS: usize>(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::aarch64::*;

    let mut acc = vdupq_n_f32(0.0);
    let mut offset = 0usize;
    while offset < CHUNKS * 4 {
        let lhs = vld1q_f32(left.as_ptr().add(offset));
        let rhs = vld1q_f32(right.as_ptr().add(offset));
        let diff = vsubq_f32(lhs, rhs);
        acc = vfmaq_f32(acc, diff, diff);
        offset += 4;
    }
    vaddvq_f32(acc)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn scaled_add_assign_neon(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::aarch64::*;

    let width = 4usize;
    let scale_vec = vdupq_n_f32(scale);
    let unrolled = dst.len() / (width * 4) * (width * 4);
    let vectorized = dst.len() / width * width;
    for offset in (0..unrolled).step_by(width * 4) {
        let lhs0 = vld1q_f32(dst.as_ptr().add(offset));
        let rhs0 = vld1q_f32(src.as_ptr().add(offset));
        vst1q_f32(
            dst.as_mut_ptr().add(offset),
            vfmaq_f32(lhs0, rhs0, scale_vec),
        );

        let lhs1 = vld1q_f32(dst.as_ptr().add(offset + width));
        let rhs1 = vld1q_f32(src.as_ptr().add(offset + width));
        vst1q_f32(
            dst.as_mut_ptr().add(offset + width),
            vfmaq_f32(lhs1, rhs1, scale_vec),
        );

        let lhs2 = vld1q_f32(dst.as_ptr().add(offset + width * 2));
        let rhs2 = vld1q_f32(src.as_ptr().add(offset + width * 2));
        vst1q_f32(
            dst.as_mut_ptr().add(offset + width * 2),
            vfmaq_f32(lhs2, rhs2, scale_vec),
        );

        let lhs3 = vld1q_f32(dst.as_ptr().add(offset + width * 3));
        let rhs3 = vld1q_f32(src.as_ptr().add(offset + width * 3));
        vst1q_f32(
            dst.as_mut_ptr().add(offset + width * 3),
            vfmaq_f32(lhs3, rhs3, scale_vec),
        );
    }
    for offset in (unrolled..vectorized).step_by(width) {
        let lhs = vld1q_f32(dst.as_ptr().add(offset));
        let rhs = vld1q_f32(src.as_ptr().add(offset));
        vst1q_f32(dst.as_mut_ptr().add(offset), vfmaq_f32(lhs, rhs, scale_vec));
    }
    for offset in vectorized..dst.len() {
        *dst.get_unchecked_mut(offset) += *src.get_unchecked(offset) * scale;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn add_assign_neon(dst: &mut [f32], src: &[f32]) {
    use std::arch::aarch64::*;

    let width = 4usize;
    let unrolled = dst.len() / (width * 4) * (width * 4);
    let vectorized = dst.len() / width * width;
    for offset in (0..unrolled).step_by(width * 4) {
        let lhs0 = vld1q_f32(dst.as_ptr().add(offset));
        let rhs0 = vld1q_f32(src.as_ptr().add(offset));
        vst1q_f32(dst.as_mut_ptr().add(offset), vaddq_f32(lhs0, rhs0));

        let lhs1 = vld1q_f32(dst.as_ptr().add(offset + width));
        let rhs1 = vld1q_f32(src.as_ptr().add(offset + width));
        vst1q_f32(dst.as_mut_ptr().add(offset + width), vaddq_f32(lhs1, rhs1));

        let lhs2 = vld1q_f32(dst.as_ptr().add(offset + width * 2));
        let rhs2 = vld1q_f32(src.as_ptr().add(offset + width * 2));
        vst1q_f32(
            dst.as_mut_ptr().add(offset + width * 2),
            vaddq_f32(lhs2, rhs2),
        );

        let lhs3 = vld1q_f32(dst.as_ptr().add(offset + width * 3));
        let rhs3 = vld1q_f32(src.as_ptr().add(offset + width * 3));
        vst1q_f32(
            dst.as_mut_ptr().add(offset + width * 3),
            vaddq_f32(lhs3, rhs3),
        );
    }
    for offset in (unrolled..vectorized).step_by(width) {
        let lhs = vld1q_f32(dst.as_ptr().add(offset));
        let rhs = vld1q_f32(src.as_ptr().add(offset));
        vst1q_f32(dst.as_mut_ptr().add(offset), vaddq_f32(lhs, rhs));
    }
    for offset in vectorized..dst.len() {
        *dst.get_unchecked_mut(offset) += *src.get_unchecked(offset);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn argmin_neon(values: &[f32]) -> (usize, f32) {
    use std::arch::aarch64::*;

    if values.is_empty() {
        return (0, f32::INFINITY);
    }

    let width = 4usize;
    let vectorized = values.len() / width * width;
    let mut min_vec = vdupq_n_f32(f32::INFINITY);
    for offset in (0..vectorized).step_by(width) {
        let current = vld1q_f32(values.as_ptr().add(offset));
        min_vec = vminq_f32(min_vec, current);
    }

    let mut lanes = [0f32; 4];
    vst1q_f32(lanes.as_mut_ptr(), min_vec);
    let mut best_value = lanes.into_iter().fold(f32::INFINITY, f32::min);
    for &value in &values[vectorized..] {
        best_value = best_value.min(value);
    }

    let best_index = values
        .iter()
        .position(|&value| value == best_value)
        .unwrap_or(0);
    (best_index, best_value)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn select_lookup_min_neon(
    code_row: &[u8],
    lookup_tables: &[f32],
    codebook_size: usize,
    k: usize,
) -> (usize, f32) {
    use std::arch::aarch64::*;

    if k == 0 {
        return (0, f32::INFINITY);
    }

    let width = 4usize;
    let vectorized = k / width * width;
    let mut best_index = 0usize;
    let mut best_value = f32::INFINITY;

    for cluster in (0..vectorized).step_by(width) {
        let first_offset = (code_row[0] as usize) * k + cluster;
        let mut acc = vld1q_f32(lookup_tables.as_ptr().add(first_offset));
        for subspace in 1..code_row.len() {
            let row_offset = (subspace * codebook_size + code_row[subspace] as usize) * k + cluster;
            let values = vld1q_f32(lookup_tables.as_ptr().add(row_offset));
            acc = vaddq_f32(acc, values);
        }
        let mut lanes = [0f32; 4];
        vst1q_f32(lanes.as_mut_ptr(), acc);
        for (lane, &value) in lanes.iter().enumerate() {
            if value < best_value {
                best_value = value;
                best_index = cluster + lane;
            }
        }
    }

    for cluster in vectorized..k {
        let mut distance = lookup_tables[(code_row[0] as usize) * k + cluster];
        for subspace in 1..code_row.len() {
            let row_offset = (subspace * codebook_size + code_row[subspace] as usize) * k;
            distance += lookup_tables[row_offset + cluster];
        }
        if distance < best_value {
            best_value = distance;
            best_index = cluster;
        }
    }

    (best_index, best_value)
}

#[cfg(test)]
mod tests {
    use super::{
        DistanceKernel, add_assign, argmin_f32, argmin_scalar, scalar_distance, scaled_add_assign,
        select_lookup_min, select_lookup_min_scalar,
    };

    fn assert_slices_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        for (idx, (&actual_value, &expected_value)) in
            actual.iter().zip(expected.iter()).enumerate()
        {
            let diff = (actual_value - expected_value).abs();
            assert!(
                diff <= tolerance,
                "index={idx} expected {expected_value} got {actual_value} diff {diff}"
            );
        }
    }

    fn sample_vectors(len: usize) -> (Vec<f32>, Vec<f32>) {
        let left = (0..len)
            .map(|idx| ((idx * 17 + 3) % 31) as f32 / 7.0)
            .collect::<Vec<_>>();
        let right = (0..len)
            .map(|idx| ((idx * 11 + 5) % 29) as f32 / 9.0)
            .collect::<Vec<_>>();
        (left, right)
    }

    #[test]
    fn selected_kernel_matches_scalar_distance() {
        for subdim in [4usize, 8, 16, 32, 64] {
            let (left, right) = sample_vectors(subdim);
            let expected = scalar_distance(&left, &right);
            let actual = DistanceKernel::for_subdim(subdim).distance(&left, &right);
            assert!(
                (expected - actual).abs() < 1e-4,
                "subdim={subdim} expected {expected} got {actual}"
            );
        }
    }

    #[test]
    fn unsupported_subdimensions_fall_back_to_scalar() {
        assert!(matches!(
            DistanceKernel::for_subdim(7),
            DistanceKernel::Scalar
        ));
        assert!(matches!(
            DistanceKernel::for_subdim(24),
            DistanceKernel::Scalar
        ));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn aarch64_prefers_neon_for_common_subdimensions() {
        assert!(matches!(
            DistanceKernel::for_subdim(4),
            DistanceKernel::Simd4
        ));
        assert!(matches!(
            DistanceKernel::for_subdim(8),
            DistanceKernel::Simd8
        ));
        assert!(matches!(
            DistanceKernel::for_subdim(16),
            DistanceKernel::Simd16
        ));
        assert!(matches!(
            DistanceKernel::for_subdim(32),
            DistanceKernel::Simd32
        ));
        assert!(matches!(
            DistanceKernel::for_subdim(64),
            DistanceKernel::Simd64
        ));
    }

    #[test]
    fn scaled_add_assign_matches_scalar_for_irregular_lengths() {
        for len in [3usize, 5, 7, 9, 15, 17, 24, 31, 47, 65, 96] {
            let scale = 3.25f32;
            let mut actual = (0..len)
                .map(|idx| ((idx * 19 + 5) % 23) as f32 / 11.0)
                .collect::<Vec<_>>();
            let src = (0..len)
                .map(|idx| ((idx * 13 + 7) % 29) as f32 / 17.0)
                .collect::<Vec<_>>();
            let mut expected = actual.clone();
            for (dst_value, src_value) in expected.iter_mut().zip(src.iter()) {
                *dst_value += *src_value * scale;
            }
            scaled_add_assign(&mut actual, &src, scale);
            assert_slices_close(&actual, &expected, 1.0e-6);
        }
    }

    #[test]
    fn add_assign_matches_scalar_for_irregular_lengths() {
        for len in [3usize, 5, 7, 9, 15, 17, 24, 31, 47, 65, 96] {
            let mut actual = (0..len)
                .map(|idx| ((idx * 19 + 5) % 23) as f32 / 11.0)
                .collect::<Vec<_>>();
            let src = (0..len)
                .map(|idx| ((idx * 13 + 7) % 29) as f32 / 17.0)
                .collect::<Vec<_>>();
            let mut expected = actual.clone();
            for (dst_value, src_value) in expected.iter_mut().zip(src.iter()) {
                *dst_value += *src_value;
            }
            add_assign(&mut actual, &src);
            assert_slices_close(&actual, &expected, 1.0e-6);
        }
    }

    #[test]
    fn argmin_matches_scalar_and_preserves_first_tie() {
        for len in [1usize, 3, 5, 7, 16, 31, 64, 96, 257] {
            let values = (0..len)
                .map(|idx| ((idx * 13 + 9) % 37) as f32 / 11.0 + idx as f32 * 0.001)
                .collect::<Vec<_>>();
            assert_eq!(argmin_f32(&values), argmin_scalar(&values));
        }

        let tied = [4.0f32, 2.0, 3.0, 2.0, 2.0, 5.0];
        assert_eq!(argmin_f32(&tied), (1, 2.0));
    }

    #[test]
    fn lookup_min_matches_scalar() {
        let num_subquantizers = 6usize;
        let codebook_size = 8usize;
        let k = 20usize;
        let code_row = [3u8, 1, 7, 0, 4, 5];
        let mut lookup_tables = vec![0.0f32; num_subquantizers * codebook_size * k];
        for (idx, value) in lookup_tables.iter_mut().enumerate() {
            *value = ((idx * 17 + 5) % 101) as f32 / 13.0;
        }

        assert_eq!(
            select_lookup_min(&code_row, &lookup_tables, codebook_size, k),
            select_lookup_min_scalar(&code_row, &lookup_tables, codebook_size, k)
        );

        for cluster in 0..k {
            let offset = (code_row[0] as usize) * k + cluster;
            lookup_tables[offset] = 10.0;
        }
        let forced_best = 7usize;
        for subspace in 0..num_subquantizers {
            let row_offset = (subspace * codebook_size + code_row[subspace] as usize) * k;
            lookup_tables[row_offset + forced_best] = -1.0 - subspace as f32;
        }
        assert_eq!(
            select_lookup_min(&code_row, &lookup_tables, codebook_size, k),
            select_lookup_min_scalar(&code_row, &lookup_tables, codebook_size, k)
        );
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn avx512_kernels_match_scalar_when_available() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            return;
        }

        for subdim in [16usize, 32, 64] {
            let (left, right) = sample_vectors(subdim);
            let expected = scalar_distance(&left, &right);
            let actual = unsafe {
                match subdim {
                    16 => super::simd16_distance_avx512_impl(&left, &right),
                    32 => super::simd32_distance_avx512_impl(&left, &right),
                    64 => super::simd64_distance_avx512_impl(&left, &right),
                    _ => unreachable!(),
                }
            };
            assert!(
                (expected - actual).abs() < 1e-4,
                "subdim={subdim} expected {expected} got {actual}"
            );
        }

        let scale = 2.5f32;
        let mut actual = (0..97)
            .map(|idx| ((idx * 7 + 3) % 41) as f32 / 9.0)
            .collect::<Vec<_>>();
        let src = (0..97)
            .map(|idx| ((idx * 13 + 11) % 53) as f32 / 17.0)
            .collect::<Vec<_>>();
        let mut expected = actual.clone();
        for (dst_value, src_value) in expected.iter_mut().zip(src.iter()) {
            *dst_value += *src_value * scale;
        }
        unsafe { super::scaled_add_assign_avx512(&mut actual, &src, scale) };
        assert_slices_close(&actual, &expected, 1.0e-6);

        let values = (0..257)
            .map(|idx| ((idx * 19 + 17) % 67) as f32 / 13.0 + idx as f32 * 0.0001)
            .collect::<Vec<_>>();
        assert_eq!(
            unsafe { super::argmin_avx512(&values) },
            argmin_scalar(&values)
        );

        let num_subquantizers = 5usize;
        let codebook_size = 8usize;
        let k = 41usize;
        let code_row = [3u8, 1, 7, 0, 4];
        let mut lookup_tables = vec![0.0f32; num_subquantizers * codebook_size * k];
        for (idx, value) in lookup_tables.iter_mut().enumerate() {
            *value = ((idx * 23 + 5) % 131) as f32 / 19.0;
        }
        assert_eq!(
            unsafe { super::select_lookup_min_avx512(&code_row, &lookup_tables, codebook_size, k) },
            select_lookup_min_scalar(&code_row, &lookup_tables, codebook_size, k)
        );
    }
}
