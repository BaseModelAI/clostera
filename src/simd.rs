#![allow(unsafe_op_in_unsafe_fn)]

use std::{env, sync::OnceLock};

#[derive(Clone, Copy, Debug)]
pub enum DistanceKernel {
    Scalar,
    Slice,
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn avx512_auto_enabled() -> bool {
    let preference = simd_preference();
    if preference == SimdPreference::Avx512 {
        return std::arch::is_x86_feature_detected!("avx512f");
    }
    if preference != SimdPreference::Auto || !std::arch::is_x86_feature_detected!("avx512f") {
        return false;
    }
    !matches!(
        env::var("CLOSTERA_AVX512_AUTO")
            .unwrap_or_else(|_| "1".to_owned())
            .to_ascii_lowercase()
            .replace('-', "")
            .replace('_', "")
            .as_str(),
        "0" | "false" | "no" | "off" | "disable" | "disabled"
    )
}

impl DistanceKernel {
    pub fn for_subdim(subdim: usize) -> Self {
        if simd_preference() == SimdPreference::Scalar {
            return Self::Scalar;
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let preference = simd_preference();
            if avx512_auto_enabled() {
                return match subdim {
                    16 => Self::Avx512_16,
                    32 => Self::Avx512_32,
                    64 => Self::Avx512_64,
                    8 if std::arch::is_x86_feature_detected!("avx2") => Self::Simd8,
                    4 if std::arch::is_x86_feature_detected!("sse") => Self::Simd4,
                    _ => Self::Slice,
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
                            Self::Slice
                        }
                    }
                };
            }
            if std::arch::is_x86_feature_detected!("sse") && subdim == 4 {
                return Self::Simd4;
            }
            return Self::Slice;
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
                    _ => Self::Slice,
                }
            } else {
                Self::Scalar
            }
        }

        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64")))]
        Self::Scalar
    }

    #[inline]
    pub fn distance(self, left: &[f32], right: &[f32]) -> f32 {
        match self {
            Self::Scalar => scalar_distance(left, right),
            Self::Slice => l2_distance_any(left, right),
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
            if avx512_auto_enabled() {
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
pub fn l2_distance_any(left: &[f32], right: &[f32]) -> f32 {
    debug_assert_eq!(left.len(), right.len());
    match selected_slice_kernel() {
        SliceKernel::Scalar => scalar_distance(left, right),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SliceKernel::Avx2 => unsafe { l2_distance_avx2(left, right) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SliceKernel::Avx512 => unsafe { l2_distance_avx512(left, right) },
        #[cfg(target_arch = "aarch64")]
        SliceKernel::Neon => unsafe { l2_distance_neon(left, right) },
    }
}

#[inline]
pub fn nearest_l2_center_any(row: &[f32], centers: &[f32], k: usize, dim: usize) -> (usize, f32) {
    debug_assert_eq!(row.len(), dim);
    debug_assert_eq!(centers.len(), k * dim);
    match selected_slice_kernel() {
        SliceKernel::Scalar => nearest_l2_center_scalar(row, centers, k, dim),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SliceKernel::Avx2 => unsafe { nearest_l2_center_avx2(row, centers, k, dim) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SliceKernel::Avx512 => unsafe { nearest_l2_center_avx512(row, centers, k, dim) },
        #[cfg(target_arch = "aarch64")]
        SliceKernel::Neon => unsafe { nearest_l2_center_neon(row, centers, k, dim) },
    }
}

#[inline]
pub fn nearest_dot_center_any(row: &[f32], centers: &[f32], k: usize, dim: usize) -> (usize, f32) {
    debug_assert_eq!(row.len(), dim);
    debug_assert_eq!(centers.len(), k * dim);
    match selected_slice_kernel() {
        SliceKernel::Scalar => nearest_dot_center_scalar(row, centers, k, dim),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SliceKernel::Avx2 => unsafe { nearest_dot_center_avx2(row, centers, k, dim) },
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        SliceKernel::Avx512 => unsafe { nearest_dot_center_avx512(row, centers, k, dim) },
        #[cfg(target_arch = "aarch64")]
        SliceKernel::Neon => unsafe { nearest_dot_center_neon(row, centers, k, dim) },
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
fn nearest_l2_center_scalar(row: &[f32], centers: &[f32], k: usize, dim: usize) -> (usize, f32) {
    let mut best_label = 0usize;
    let mut best_distance = f32::INFINITY;
    let mut base = 0usize;
    while base + 4 <= k {
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let center0 = base * dim;
        let center1 = center0 + dim;
        let center2 = center1 + dim;
        let center3 = center2 + dim;
        for d in 0..dim {
            let value = row[d];
            let diff0 = value - centers[center0 + d];
            let diff1 = value - centers[center1 + d];
            let diff2 = value - centers[center2 + d];
            let diff3 = value - centers[center3 + d];
            acc0 += diff0 * diff0;
            acc1 += diff1 * diff1;
            acc2 += diff2 * diff2;
            acc3 += diff3 * diff3;
        }
        if acc0 < best_distance {
            best_distance = acc0;
            best_label = base;
        }
        if acc1 < best_distance {
            best_distance = acc1;
            best_label = base + 1;
        }
        if acc2 < best_distance {
            best_distance = acc2;
            best_label = base + 2;
        }
        if acc3 < best_distance {
            best_distance = acc3;
            best_label = base + 3;
        }
        base += 4;
    }
    for center in base..k {
        let offset = center * dim;
        let distance = scalar_distance(row, &centers[offset..offset + dim]);
        if distance < best_distance {
            best_distance = distance;
            best_label = center;
        }
    }
    (best_label, best_distance)
}

#[inline]
fn scalar_dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right.iter())
        .map(|(lhs, rhs)| lhs * rhs)
        .sum()
}

#[inline]
fn nearest_dot_center_scalar(row: &[f32], centers: &[f32], k: usize, dim: usize) -> (usize, f32) {
    let mut best_label = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    let mut base = 0usize;
    while base + 4 <= k {
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let center0 = base * dim;
        let center1 = center0 + dim;
        let center2 = center1 + dim;
        let center3 = center2 + dim;
        for d in 0..dim {
            let value = row[d];
            acc0 += value * centers[center0 + d];
            acc1 += value * centers[center1 + d];
            acc2 += value * centers[center2 + d];
            acc3 += value * centers[center3 + d];
        }
        if acc0 > best_score {
            best_score = acc0;
            best_label = base;
        }
        if acc1 > best_score {
            best_score = acc1;
            best_label = base + 1;
        }
        if acc2 > best_score {
            best_score = acc2;
            best_label = base + 2;
        }
        if acc3 > best_score {
            best_score = acc3;
            best_label = base + 3;
        }
        base += 4;
    }
    for center in base..k {
        let offset = center * dim;
        let score = scalar_dot(row, &centers[offset..offset + dim]);
        if score > best_score {
            best_score = score;
            best_label = center;
        }
    }
    (best_label, best_score)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn l2_distance_avx2(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let mut acc = _mm256_setzero_ps();
    let chunks = left.len() / 8;
    for idx in 0..chunks {
        let offset = idx * 8;
        let lhs = _mm256_loadu_ps(left.as_ptr().add(offset));
        let rhs = _mm256_loadu_ps(right.as_ptr().add(offset));
        let diff = _mm256_sub_ps(lhs, rhs);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(diff, diff));
    }
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    let mut total = lanes.iter().sum::<f32>();
    for idx in chunks * 8..left.len() {
        let diff = left[idx] - right[idx];
        total += diff * diff;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let mut acc = _mm256_setzero_ps();
    let chunks = left.len() / 8;
    for idx in 0..chunks {
        let offset = idx * 8;
        let lhs = _mm256_loadu_ps(left.as_ptr().add(offset));
        let rhs = _mm256_loadu_ps(right.as_ptr().add(offset));
        acc = _mm256_add_ps(acc, _mm256_mul_ps(lhs, rhs));
    }
    let mut total = reduce_sum_256(acc);
    for idx in chunks * 8..left.len() {
        total += left[idx] * right[idx];
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn nearest_dot_center_avx2(
    row: &[f32],
    centers: &[f32],
    k: usize,
    dim: usize,
) -> (usize, f32) {
    use std::arch::x86_64::*;

    let mut best_label = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    let vectorized = dim / 8 * 8;
    let mut base = 0usize;
    while base + 4 <= k {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let center0 = base * dim;
        let center1 = center0 + dim;
        let center2 = center1 + dim;
        let center3 = center2 + dim;
        for offset in (0..vectorized).step_by(8) {
            let value = _mm256_loadu_ps(row.as_ptr().add(offset));
            let c0 = _mm256_loadu_ps(centers.as_ptr().add(center0 + offset));
            let c1 = _mm256_loadu_ps(centers.as_ptr().add(center1 + offset));
            let c2 = _mm256_loadu_ps(centers.as_ptr().add(center2 + offset));
            let c3 = _mm256_loadu_ps(centers.as_ptr().add(center3 + offset));
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(value, c0));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(value, c1));
            acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(value, c2));
            acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(value, c3));
        }
        let mut score0 = reduce_sum_256(acc0);
        let mut score1 = reduce_sum_256(acc1);
        let mut score2 = reduce_sum_256(acc2);
        let mut score3 = reduce_sum_256(acc3);
        for d in vectorized..dim {
            let value = *row.get_unchecked(d);
            score0 += value * *centers.get_unchecked(center0 + d);
            score1 += value * *centers.get_unchecked(center1 + d);
            score2 += value * *centers.get_unchecked(center2 + d);
            score3 += value * *centers.get_unchecked(center3 + d);
        }
        if score0 > best_score {
            best_score = score0;
            best_label = base;
        }
        if score1 > best_score {
            best_score = score1;
            best_label = base + 1;
        }
        if score2 > best_score {
            best_score = score2;
            best_label = base + 2;
        }
        if score3 > best_score {
            best_score = score3;
            best_label = base + 3;
        }
        base += 4;
    }
    for center in base..k {
        let offset = center * dim;
        let score = dot_avx2(row, &centers[offset..offset + dim]);
        if score > best_score {
            best_score = score;
            best_label = center;
        }
    }
    (best_label, best_score)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn nearest_l2_center_avx2(
    row: &[f32],
    centers: &[f32],
    k: usize,
    dim: usize,
) -> (usize, f32) {
    use std::arch::x86_64::*;

    let mut best_label = 0usize;
    let mut best_distance = f32::INFINITY;
    let vectorized = dim / 8 * 8;
    let mut base = 0usize;
    while base + 4 <= k {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let center0 = base * dim;
        let center1 = center0 + dim;
        let center2 = center1 + dim;
        let center3 = center2 + dim;
        for offset in (0..vectorized).step_by(8) {
            let value = _mm256_loadu_ps(row.as_ptr().add(offset));
            let c0 = _mm256_loadu_ps(centers.as_ptr().add(center0 + offset));
            let c1 = _mm256_loadu_ps(centers.as_ptr().add(center1 + offset));
            let c2 = _mm256_loadu_ps(centers.as_ptr().add(center2 + offset));
            let c3 = _mm256_loadu_ps(centers.as_ptr().add(center3 + offset));
            let d0 = _mm256_sub_ps(value, c0);
            let d1 = _mm256_sub_ps(value, c1);
            let d2 = _mm256_sub_ps(value, c2);
            let d3 = _mm256_sub_ps(value, c3);
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(d0, d0));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(d1, d1));
            acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(d2, d2));
            acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(d3, d3));
        }
        let mut dist0 = reduce_sum_256(acc0);
        let mut dist1 = reduce_sum_256(acc1);
        let mut dist2 = reduce_sum_256(acc2);
        let mut dist3 = reduce_sum_256(acc3);
        for d in vectorized..dim {
            let value = *row.get_unchecked(d);
            let diff0 = value - *centers.get_unchecked(center0 + d);
            let diff1 = value - *centers.get_unchecked(center1 + d);
            let diff2 = value - *centers.get_unchecked(center2 + d);
            let diff3 = value - *centers.get_unchecked(center3 + d);
            dist0 += diff0 * diff0;
            dist1 += diff1 * diff1;
            dist2 += diff2 * diff2;
            dist3 += diff3 * diff3;
        }
        if dist0 < best_distance {
            best_distance = dist0;
            best_label = base;
        }
        if dist1 < best_distance {
            best_distance = dist1;
            best_label = base + 1;
        }
        if dist2 < best_distance {
            best_distance = dist2;
            best_label = base + 2;
        }
        if dist3 < best_distance {
            best_distance = dist3;
            best_label = base + 3;
        }
        base += 4;
    }
    for center in base..k {
        let offset = center * dim;
        let distance = l2_distance_avx2(row, &centers[offset..offset + dim]);
        if distance < best_distance {
            best_distance = distance;
            best_label = center;
        }
    }
    (best_label, best_distance)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn l2_distance_avx512(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let mut acc = _mm512_setzero_ps();
    let chunks = left.len() / 16;
    for idx in 0..chunks {
        let offset = idx * 16;
        let lhs = _mm512_loadu_ps(left.as_ptr().add(offset));
        let rhs = _mm512_loadu_ps(right.as_ptr().add(offset));
        let diff = _mm512_sub_ps(lhs, rhs);
        acc = _mm512_add_ps(acc, _mm512_mul_ps(diff, diff));
    }
    let mut lanes = [0.0f32; 16];
    _mm512_storeu_ps(lanes.as_mut_ptr(), acc);
    let mut total = lanes.iter().sum::<f32>();
    for idx in chunks * 16..left.len() {
        let diff = left[idx] - right[idx];
        total += diff * diff;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot_avx512(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let mut acc = _mm512_setzero_ps();
    let chunks = left.len() / 16;
    for idx in 0..chunks {
        let offset = idx * 16;
        let lhs = _mm512_loadu_ps(left.as_ptr().add(offset));
        let rhs = _mm512_loadu_ps(right.as_ptr().add(offset));
        acc = _mm512_add_ps(acc, _mm512_mul_ps(lhs, rhs));
    }
    let mut total = reduce_sum_512(acc);
    for idx in chunks * 16..left.len() {
        total += left[idx] * right[idx];
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn nearest_dot_center_avx512(
    row: &[f32],
    centers: &[f32],
    k: usize,
    dim: usize,
) -> (usize, f32) {
    use std::arch::x86_64::*;

    let mut best_label = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    let vectorized = dim / 16 * 16;
    let mut base = 0usize;
    while base + 8 <= k {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut acc4 = _mm512_setzero_ps();
        let mut acc5 = _mm512_setzero_ps();
        let mut acc6 = _mm512_setzero_ps();
        let mut acc7 = _mm512_setzero_ps();
        let center0 = base * dim;
        let center1 = center0 + dim;
        let center2 = center1 + dim;
        let center3 = center2 + dim;
        let center4 = center3 + dim;
        let center5 = center4 + dim;
        let center6 = center5 + dim;
        let center7 = center6 + dim;
        for offset in (0..vectorized).step_by(16) {
            let value = _mm512_loadu_ps(row.as_ptr().add(offset));
            let c0 = _mm512_loadu_ps(centers.as_ptr().add(center0 + offset));
            let c1 = _mm512_loadu_ps(centers.as_ptr().add(center1 + offset));
            let c2 = _mm512_loadu_ps(centers.as_ptr().add(center2 + offset));
            let c3 = _mm512_loadu_ps(centers.as_ptr().add(center3 + offset));
            let c4 = _mm512_loadu_ps(centers.as_ptr().add(center4 + offset));
            let c5 = _mm512_loadu_ps(centers.as_ptr().add(center5 + offset));
            let c6 = _mm512_loadu_ps(centers.as_ptr().add(center6 + offset));
            let c7 = _mm512_loadu_ps(centers.as_ptr().add(center7 + offset));
            acc0 = _mm512_add_ps(acc0, _mm512_mul_ps(value, c0));
            acc1 = _mm512_add_ps(acc1, _mm512_mul_ps(value, c1));
            acc2 = _mm512_add_ps(acc2, _mm512_mul_ps(value, c2));
            acc3 = _mm512_add_ps(acc3, _mm512_mul_ps(value, c3));
            acc4 = _mm512_add_ps(acc4, _mm512_mul_ps(value, c4));
            acc5 = _mm512_add_ps(acc5, _mm512_mul_ps(value, c5));
            acc6 = _mm512_add_ps(acc6, _mm512_mul_ps(value, c6));
            acc7 = _mm512_add_ps(acc7, _mm512_mul_ps(value, c7));
        }
        let mut score0 = reduce_sum_512(acc0);
        let mut score1 = reduce_sum_512(acc1);
        let mut score2 = reduce_sum_512(acc2);
        let mut score3 = reduce_sum_512(acc3);
        let mut score4 = reduce_sum_512(acc4);
        let mut score5 = reduce_sum_512(acc5);
        let mut score6 = reduce_sum_512(acc6);
        let mut score7 = reduce_sum_512(acc7);
        for d in vectorized..dim {
            let value = *row.get_unchecked(d);
            score0 += value * *centers.get_unchecked(center0 + d);
            score1 += value * *centers.get_unchecked(center1 + d);
            score2 += value * *centers.get_unchecked(center2 + d);
            score3 += value * *centers.get_unchecked(center3 + d);
            score4 += value * *centers.get_unchecked(center4 + d);
            score5 += value * *centers.get_unchecked(center5 + d);
            score6 += value * *centers.get_unchecked(center6 + d);
            score7 += value * *centers.get_unchecked(center7 + d);
        }
        if score0 > best_score {
            best_score = score0;
            best_label = base;
        }
        if score1 > best_score {
            best_score = score1;
            best_label = base + 1;
        }
        if score2 > best_score {
            best_score = score2;
            best_label = base + 2;
        }
        if score3 > best_score {
            best_score = score3;
            best_label = base + 3;
        }
        if score4 > best_score {
            best_score = score4;
            best_label = base + 4;
        }
        if score5 > best_score {
            best_score = score5;
            best_label = base + 5;
        }
        if score6 > best_score {
            best_score = score6;
            best_label = base + 6;
        }
        if score7 > best_score {
            best_score = score7;
            best_label = base + 7;
        }
        base += 8;
    }
    for center in base..k {
        let offset = center * dim;
        let score = dot_avx512(row, &centers[offset..offset + dim]);
        if score > best_score {
            best_score = score;
            best_label = center;
        }
    }
    (best_label, best_score)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn nearest_l2_center_avx512(
    row: &[f32],
    centers: &[f32],
    k: usize,
    dim: usize,
) -> (usize, f32) {
    use std::arch::x86_64::*;

    let mut best_label = 0usize;
    let mut best_distance = f32::INFINITY;
    let vectorized = dim / 16 * 16;
    let mut base = 0usize;
    while base + 8 <= k {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let mut acc4 = _mm512_setzero_ps();
        let mut acc5 = _mm512_setzero_ps();
        let mut acc6 = _mm512_setzero_ps();
        let mut acc7 = _mm512_setzero_ps();
        let center0 = base * dim;
        let center1 = center0 + dim;
        let center2 = center1 + dim;
        let center3 = center2 + dim;
        let center4 = center3 + dim;
        let center5 = center4 + dim;
        let center6 = center5 + dim;
        let center7 = center6 + dim;
        for offset in (0..vectorized).step_by(16) {
            let value = _mm512_loadu_ps(row.as_ptr().add(offset));
            let c0 = _mm512_loadu_ps(centers.as_ptr().add(center0 + offset));
            let c1 = _mm512_loadu_ps(centers.as_ptr().add(center1 + offset));
            let c2 = _mm512_loadu_ps(centers.as_ptr().add(center2 + offset));
            let c3 = _mm512_loadu_ps(centers.as_ptr().add(center3 + offset));
            let c4 = _mm512_loadu_ps(centers.as_ptr().add(center4 + offset));
            let c5 = _mm512_loadu_ps(centers.as_ptr().add(center5 + offset));
            let c6 = _mm512_loadu_ps(centers.as_ptr().add(center6 + offset));
            let c7 = _mm512_loadu_ps(centers.as_ptr().add(center7 + offset));
            let d0 = _mm512_sub_ps(value, c0);
            let d1 = _mm512_sub_ps(value, c1);
            let d2 = _mm512_sub_ps(value, c2);
            let d3 = _mm512_sub_ps(value, c3);
            let d4 = _mm512_sub_ps(value, c4);
            let d5 = _mm512_sub_ps(value, c5);
            let d6 = _mm512_sub_ps(value, c6);
            let d7 = _mm512_sub_ps(value, c7);
            acc0 = _mm512_add_ps(acc0, _mm512_mul_ps(d0, d0));
            acc1 = _mm512_add_ps(acc1, _mm512_mul_ps(d1, d1));
            acc2 = _mm512_add_ps(acc2, _mm512_mul_ps(d2, d2));
            acc3 = _mm512_add_ps(acc3, _mm512_mul_ps(d3, d3));
            acc4 = _mm512_add_ps(acc4, _mm512_mul_ps(d4, d4));
            acc5 = _mm512_add_ps(acc5, _mm512_mul_ps(d5, d5));
            acc6 = _mm512_add_ps(acc6, _mm512_mul_ps(d6, d6));
            acc7 = _mm512_add_ps(acc7, _mm512_mul_ps(d7, d7));
        }
        let mut dist0 = reduce_sum_512(acc0);
        let mut dist1 = reduce_sum_512(acc1);
        let mut dist2 = reduce_sum_512(acc2);
        let mut dist3 = reduce_sum_512(acc3);
        let mut dist4 = reduce_sum_512(acc4);
        let mut dist5 = reduce_sum_512(acc5);
        let mut dist6 = reduce_sum_512(acc6);
        let mut dist7 = reduce_sum_512(acc7);
        for d in vectorized..dim {
            let value = *row.get_unchecked(d);
            let diff0 = value - *centers.get_unchecked(center0 + d);
            let diff1 = value - *centers.get_unchecked(center1 + d);
            let diff2 = value - *centers.get_unchecked(center2 + d);
            let diff3 = value - *centers.get_unchecked(center3 + d);
            let diff4 = value - *centers.get_unchecked(center4 + d);
            let diff5 = value - *centers.get_unchecked(center5 + d);
            let diff6 = value - *centers.get_unchecked(center6 + d);
            let diff7 = value - *centers.get_unchecked(center7 + d);
            dist0 += diff0 * diff0;
            dist1 += diff1 * diff1;
            dist2 += diff2 * diff2;
            dist3 += diff3 * diff3;
            dist4 += diff4 * diff4;
            dist5 += diff5 * diff5;
            dist6 += diff6 * diff6;
            dist7 += diff7 * diff7;
        }
        if dist0 < best_distance {
            best_distance = dist0;
            best_label = base;
        }
        if dist1 < best_distance {
            best_distance = dist1;
            best_label = base + 1;
        }
        if dist2 < best_distance {
            best_distance = dist2;
            best_label = base + 2;
        }
        if dist3 < best_distance {
            best_distance = dist3;
            best_label = base + 3;
        }
        if dist4 < best_distance {
            best_distance = dist4;
            best_label = base + 4;
        }
        if dist5 < best_distance {
            best_distance = dist5;
            best_label = base + 5;
        }
        if dist6 < best_distance {
            best_distance = dist6;
            best_label = base + 6;
        }
        if dist7 < best_distance {
            best_distance = dist7;
            best_label = base + 7;
        }
        base += 8;
    }
    while base + 4 <= k {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut acc2 = _mm512_setzero_ps();
        let mut acc3 = _mm512_setzero_ps();
        let center0 = base * dim;
        let center1 = center0 + dim;
        let center2 = center1 + dim;
        let center3 = center2 + dim;
        for offset in (0..vectorized).step_by(16) {
            let value = _mm512_loadu_ps(row.as_ptr().add(offset));
            let c0 = _mm512_loadu_ps(centers.as_ptr().add(center0 + offset));
            let c1 = _mm512_loadu_ps(centers.as_ptr().add(center1 + offset));
            let c2 = _mm512_loadu_ps(centers.as_ptr().add(center2 + offset));
            let c3 = _mm512_loadu_ps(centers.as_ptr().add(center3 + offset));
            let d0 = _mm512_sub_ps(value, c0);
            let d1 = _mm512_sub_ps(value, c1);
            let d2 = _mm512_sub_ps(value, c2);
            let d3 = _mm512_sub_ps(value, c3);
            acc0 = _mm512_add_ps(acc0, _mm512_mul_ps(d0, d0));
            acc1 = _mm512_add_ps(acc1, _mm512_mul_ps(d1, d1));
            acc2 = _mm512_add_ps(acc2, _mm512_mul_ps(d2, d2));
            acc3 = _mm512_add_ps(acc3, _mm512_mul_ps(d3, d3));
        }
        let mut dist0 = reduce_sum_512(acc0);
        let mut dist1 = reduce_sum_512(acc1);
        let mut dist2 = reduce_sum_512(acc2);
        let mut dist3 = reduce_sum_512(acc3);
        for d in vectorized..dim {
            let value = *row.get_unchecked(d);
            let diff0 = value - *centers.get_unchecked(center0 + d);
            let diff1 = value - *centers.get_unchecked(center1 + d);
            let diff2 = value - *centers.get_unchecked(center2 + d);
            let diff3 = value - *centers.get_unchecked(center3 + d);
            dist0 += diff0 * diff0;
            dist1 += diff1 * diff1;
            dist2 += diff2 * diff2;
            dist3 += diff3 * diff3;
        }
        if dist0 < best_distance {
            best_distance = dist0;
            best_label = base;
        }
        if dist1 < best_distance {
            best_distance = dist1;
            best_label = base + 1;
        }
        if dist2 < best_distance {
            best_distance = dist2;
            best_label = base + 2;
        }
        if dist3 < best_distance {
            best_distance = dist3;
            best_label = base + 3;
        }
        base += 4;
    }
    for center in base..k {
        let offset = center * dim;
        let distance = l2_distance_avx512(row, &centers[offset..offset + dim]);
        if distance < best_distance {
            best_distance = distance;
            best_label = center;
        }
    }
    (best_label, best_distance)
}

#[cfg(target_arch = "aarch64")]
unsafe fn l2_distance_neon(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::aarch64::*;

    let mut acc = vdupq_n_f32(0.0);
    let chunks = left.len() / 4;
    for idx in 0..chunks {
        let offset = idx * 4;
        let lhs = vld1q_f32(left.as_ptr().add(offset));
        let rhs = vld1q_f32(right.as_ptr().add(offset));
        let diff = vsubq_f32(lhs, rhs);
        acc = vmlaq_f32(acc, diff, diff);
    }
    let mut lanes = [0.0f32; 4];
    vst1q_f32(lanes.as_mut_ptr(), acc);
    let mut total = lanes.iter().sum::<f32>();
    for idx in chunks * 4..left.len() {
        let diff = left[idx] - right[idx];
        total += diff * diff;
    }
    total
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_neon(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::aarch64::*;

    let mut acc = vdupq_n_f32(0.0);
    let chunks = left.len() / 4;
    for idx in 0..chunks {
        let offset = idx * 4;
        let lhs = vld1q_f32(left.as_ptr().add(offset));
        let rhs = vld1q_f32(right.as_ptr().add(offset));
        acc = vmlaq_f32(acc, lhs, rhs);
    }
    let mut lanes = [0.0f32; 4];
    vst1q_f32(lanes.as_mut_ptr(), acc);
    let mut total = lanes.iter().sum::<f32>();
    for idx in chunks * 4..left.len() {
        total += left[idx] * right[idx];
    }
    total
}

#[cfg(target_arch = "aarch64")]
unsafe fn nearest_dot_center_neon(
    row: &[f32],
    centers: &[f32],
    k: usize,
    dim: usize,
) -> (usize, f32) {
    use std::arch::aarch64::*;

    let mut best_label = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    let vectorized = dim / 4 * 4;
    let mut base = 0usize;
    while base + 4 <= k {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        let center0 = base * dim;
        let center1 = center0 + dim;
        let center2 = center1 + dim;
        let center3 = center2 + dim;
        for offset in (0..vectorized).step_by(4) {
            let value = vld1q_f32(row.as_ptr().add(offset));
            let c0 = vld1q_f32(centers.as_ptr().add(center0 + offset));
            let c1 = vld1q_f32(centers.as_ptr().add(center1 + offset));
            let c2 = vld1q_f32(centers.as_ptr().add(center2 + offset));
            let c3 = vld1q_f32(centers.as_ptr().add(center3 + offset));
            acc0 = vmlaq_f32(acc0, value, c0);
            acc1 = vmlaq_f32(acc1, value, c1);
            acc2 = vmlaq_f32(acc2, value, c2);
            acc3 = vmlaq_f32(acc3, value, c3);
        }
        let mut lanes = [0.0f32; 4];
        vst1q_f32(lanes.as_mut_ptr(), acc0);
        let mut score0 = lanes.iter().sum::<f32>();
        vst1q_f32(lanes.as_mut_ptr(), acc1);
        let mut score1 = lanes.iter().sum::<f32>();
        vst1q_f32(lanes.as_mut_ptr(), acc2);
        let mut score2 = lanes.iter().sum::<f32>();
        vst1q_f32(lanes.as_mut_ptr(), acc3);
        let mut score3 = lanes.iter().sum::<f32>();
        for d in vectorized..dim {
            let value = *row.get_unchecked(d);
            score0 += value * *centers.get_unchecked(center0 + d);
            score1 += value * *centers.get_unchecked(center1 + d);
            score2 += value * *centers.get_unchecked(center2 + d);
            score3 += value * *centers.get_unchecked(center3 + d);
        }
        if score0 > best_score {
            best_score = score0;
            best_label = base;
        }
        if score1 > best_score {
            best_score = score1;
            best_label = base + 1;
        }
        if score2 > best_score {
            best_score = score2;
            best_label = base + 2;
        }
        if score3 > best_score {
            best_score = score3;
            best_label = base + 3;
        }
        base += 4;
    }
    for center in base..k {
        let offset = center * dim;
        let score = dot_neon(row, &centers[offset..offset + dim]);
        if score > best_score {
            best_score = score;
            best_label = center;
        }
    }
    (best_label, best_score)
}

#[cfg(target_arch = "aarch64")]
unsafe fn nearest_l2_center_neon(
    row: &[f32],
    centers: &[f32],
    k: usize,
    dim: usize,
) -> (usize, f32) {
    use std::arch::aarch64::*;

    let mut best_label = 0usize;
    let mut best_distance = f32::INFINITY;
    let vectorized = dim / 4 * 4;
    let mut base = 0usize;
    while base + 4 <= k {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        let center0 = base * dim;
        let center1 = center0 + dim;
        let center2 = center1 + dim;
        let center3 = center2 + dim;
        for offset in (0..vectorized).step_by(4) {
            let value = vld1q_f32(row.as_ptr().add(offset));
            let c0 = vld1q_f32(centers.as_ptr().add(center0 + offset));
            let c1 = vld1q_f32(centers.as_ptr().add(center1 + offset));
            let c2 = vld1q_f32(centers.as_ptr().add(center2 + offset));
            let c3 = vld1q_f32(centers.as_ptr().add(center3 + offset));
            let d0 = vsubq_f32(value, c0);
            let d1 = vsubq_f32(value, c1);
            let d2 = vsubq_f32(value, c2);
            let d3 = vsubq_f32(value, c3);
            acc0 = vmlaq_f32(acc0, d0, d0);
            acc1 = vmlaq_f32(acc1, d1, d1);
            acc2 = vmlaq_f32(acc2, d2, d2);
            acc3 = vmlaq_f32(acc3, d3, d3);
        }
        let mut lanes = [0.0f32; 4];
        vst1q_f32(lanes.as_mut_ptr(), acc0);
        let mut dist0 = lanes.iter().sum::<f32>();
        vst1q_f32(lanes.as_mut_ptr(), acc1);
        let mut dist1 = lanes.iter().sum::<f32>();
        vst1q_f32(lanes.as_mut_ptr(), acc2);
        let mut dist2 = lanes.iter().sum::<f32>();
        vst1q_f32(lanes.as_mut_ptr(), acc3);
        let mut dist3 = lanes.iter().sum::<f32>();
        for d in vectorized..dim {
            let value = *row.get_unchecked(d);
            let diff0 = value - *centers.get_unchecked(center0 + d);
            let diff1 = value - *centers.get_unchecked(center1 + d);
            let diff2 = value - *centers.get_unchecked(center2 + d);
            let diff3 = value - *centers.get_unchecked(center3 + d);
            dist0 += diff0 * diff0;
            dist1 += diff1 * diff1;
            dist2 += diff2 * diff2;
            dist3 += diff3 * diff3;
        }
        if dist0 < best_distance {
            best_distance = dist0;
            best_label = base;
        }
        if dist1 < best_distance {
            best_distance = dist1;
            best_label = base + 1;
        }
        if dist2 < best_distance {
            best_distance = dist2;
            best_label = base + 2;
        }
        if dist3 < best_distance {
            best_distance = dist3;
            best_label = base + 3;
        }
        base += 4;
    }
    for center in base..k {
        let offset = center * dim;
        let distance = l2_distance_neon(row, &centers[offset..offset + dim]);
        if distance < best_distance {
            best_distance = distance;
            best_label = center;
        }
    }
    (best_label, best_distance)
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
        DistanceKernel, add_assign, argmin_f32, argmin_scalar, nearest_dot_center_any,
        nearest_l2_center_any, scalar_distance, scaled_add_assign, select_lookup_min,
        select_lookup_min_scalar,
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
    fn arbitrary_l2_distance_matches_scalar_distance() {
        for len in [1usize, 2, 3, 7, 15, 16, 31, 63, 64, 65, 127, 257, 784, 1024] {
            let (left, right) = sample_vectors(len);
            let expected = scalar_distance(&left, &right);
            let actual = super::l2_distance_any(&left, &right);
            assert!(
                (expected - actual).abs() <= expected.abs().max(1.0) * 1.0e-5,
                "len={len} expected {expected} got {actual}"
            );
        }
    }

    #[test]
    fn nearest_l2_center_matches_scalar_reference() {
        for (k, dim) in [
            (1usize, 7usize),
            (3, 28),
            (4, 31),
            (7, 64),
            (17, 127),
            (40, 784),
        ] {
            let row = (0..dim)
                .map(|idx| ((idx * 19 + 7) % 103) as f32 / 23.0)
                .collect::<Vec<_>>();
            let centers = (0..k * dim)
                .map(|idx| ((idx * 29 + 11) % 127) as f32 / 31.0)
                .collect::<Vec<_>>();
            let mut expected = (0usize, f32::INFINITY);
            for center in 0..k {
                let offset = center * dim;
                let distance = scalar_distance(&row, &centers[offset..offset + dim]);
                if distance < expected.1 {
                    expected = (center, distance);
                }
            }
            let actual = nearest_l2_center_any(&row, &centers, k, dim);
            assert_eq!(actual.0, expected.0, "k={k} dim={dim}");
            assert!(
                (actual.1 - expected.1).abs() <= expected.1.abs().max(1.0) * 1.0e-5,
                "k={k} dim={dim} expected={} actual={}",
                expected.1,
                actual.1
            );
        }
    }

    #[test]
    fn nearest_dot_center_matches_scalar_reference() {
        for (k, dim) in [
            (1usize, 7usize),
            (3, 28),
            (4, 31),
            (7, 64),
            (17, 127),
            (80, 768),
        ] {
            let row = (0..dim)
                .map(|idx| ((idx * 19 + 7) % 103) as f32 / 23.0)
                .collect::<Vec<_>>();
            let centers = (0..k * dim)
                .map(|idx| ((idx * 29 + 11) % 127) as f32 / 31.0)
                .collect::<Vec<_>>();
            let mut expected = (0usize, f32::NEG_INFINITY);
            for center in 0..k {
                let offset = center * dim;
                let score = row
                    .iter()
                    .zip(centers[offset..offset + dim].iter())
                    .map(|(left, right)| left * right)
                    .sum::<f32>();
                if score > expected.1 {
                    expected = (center, score);
                }
            }
            let actual = nearest_dot_center_any(&row, &centers, k, dim);
            assert_eq!(actual.0, expected.0, "k={k} dim={dim}");
            assert!(
                (actual.1 - expected.1).abs() <= expected.1.abs().max(1.0) * 1.0e-5,
                "k={k} dim={dim} expected={} actual={}",
                expected.1,
                actual.1
            );
        }
    }

    #[test]
    fn unsupported_subdimensions_use_arbitrary_slice_kernel_when_available() {
        for subdim in [7usize, 24, 28] {
            let (left, right) = sample_vectors(subdim);
            let expected = scalar_distance(&left, &right);
            let kernel = DistanceKernel::for_subdim(subdim);
            let actual = kernel.distance(&left, &right);
            assert!(
                (expected - actual).abs() < 1e-4,
                "subdim={subdim} kernel={kernel:?} expected {expected} got {actual}"
            );
        }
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
