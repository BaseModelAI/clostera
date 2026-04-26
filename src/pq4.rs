#![allow(unsafe_op_in_unsafe_fn)]

use std::env;

use rayon::prelude::*;

use crate::error::{Result, invalid_argument};
use crate::simd::simd_runtime_label;

pub(crate) const PQ4_BLOCK_ROWS: usize = 32;
const PQ4_TASK_BLOCKS: usize = 8;
const PQ4_TASK_ROWS: usize = PQ4_BLOCK_ROWS * PQ4_TASK_BLOCKS;
const PQ4_LUT_SIZE: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pq4LookupCalibration {
    Global,
    PerCluster,
}

impl Pq4LookupCalibration {
    fn from_env() -> Self {
        match env::var("CLOSTERA_PQ4_LUT_CALIBRATION")
            .unwrap_or_else(|_| "global".to_owned())
            .to_ascii_lowercase()
            .replace('-', "")
            .replace('_', "")
            .as_str()
        {
            "cluster" | "percluster" | "percentroid" | "centroid" => Self::PerCluster,
            _ => Self::Global,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PackedPq4Codes {
    rows: usize,
    num_subquantizers: usize,
    pair_count: usize,
    data: Vec<u8>,
}

impl PackedPq4Codes {
    pub(crate) fn pack(codes: &[u8], rows: usize, num_subquantizers: usize) -> Result<Self> {
        let expected = rows
            .checked_mul(num_subquantizers)
            .ok_or_else(|| invalid_argument("PQ4 code shape overflows usize"))?;
        if codes.len() != expected {
            return Err(invalid_argument(
                "PQ4 code matrix length does not match shape",
            ));
        }
        let pair_count = num_subquantizers.div_ceil(2);
        let blocks = rows.div_ceil(PQ4_BLOCK_ROWS);
        let mut data = vec![0u8; blocks * pair_count * PQ4_BLOCK_ROWS];

        for row in 0..rows {
            let source = &codes[row * num_subquantizers..(row + 1) * num_subquantizers];
            let block = row / PQ4_BLOCK_ROWS;
            let lane = row % PQ4_BLOCK_ROWS;
            for pair in 0..pair_count {
                let left_idx = pair * 2;
                let left = source[left_idx];
                if left >= 16 {
                    return Err(invalid_argument("PQ4 packing requires codebook_size <= 16"));
                }
                let right = if left_idx + 1 < num_subquantizers {
                    let value = source[left_idx + 1];
                    if value >= 16 {
                        return Err(invalid_argument("PQ4 packing requires codebook_size <= 16"));
                    }
                    value
                } else {
                    0
                };
                data[Self::offset(pair_count, block, pair, lane)] = left | (right << 4);
            }
        }

        Ok(Self {
            rows,
            num_subquantizers,
            pair_count,
            data,
        })
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn num_subquantizers(&self) -> usize {
        self.num_subquantizers
    }

    pub(crate) fn pair_count(&self) -> usize {
        self.pair_count
    }

    #[inline]
    fn offset(pair_count: usize, block: usize, pair: usize, lane: usize) -> usize {
        (block * pair_count + pair) * PQ4_BLOCK_ROWS + lane
    }

    #[inline]
    pub(crate) fn byte(&self, block: usize, pair: usize, lane: usize) -> u8 {
        self.data[Self::offset(self.pair_count, block, pair, lane)]
    }

    #[inline]
    fn block_pair_ptr(&self, block: usize, pair: usize) -> *const u8 {
        self.data[Self::offset(self.pair_count, block, pair, 0)..].as_ptr()
    }

    #[cfg(test)]
    fn code_at(&self, row: usize, subquantizer: usize) -> u8 {
        let block = row / PQ4_BLOCK_ROWS;
        let lane = row % PQ4_BLOCK_ROWS;
        let byte = self.byte(block, subquantizer / 2, lane);
        if subquantizer % 2 == 0 {
            byte & 0x0f
        } else {
            byte >> 4
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct QuantizedPq4LookupTables {
    data: Vec<u8>,
    num_subquantizers: usize,
    k: usize,
    scale: f32,
    min_value: f32,
    cluster_scales: Vec<f32>,
    cluster_min_values: Vec<f32>,
    calibration: Pq4LookupCalibration,
}

impl QuantizedPq4LookupTables {
    pub(crate) fn new() -> Self {
        Self {
            data: Vec::new(),
            num_subquantizers: 0,
            k: 0,
            scale: 1.0,
            min_value: 0.0,
            cluster_scales: Vec::new(),
            cluster_min_values: Vec::new(),
            calibration: Pq4LookupCalibration::Global,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_f32(
        lookup_tables: &[f32],
        num_subquantizers: usize,
        k: usize,
    ) -> Option<Self> {
        let mut quantized = Self::new();
        quantized
            .update_from_f32(lookup_tables, num_subquantizers, k)
            .then_some(quantized)
    }

    pub(crate) fn update_from_f32(
        &mut self,
        lookup_tables: &[f32],
        num_subquantizers: usize,
        k: usize,
    ) -> bool {
        self.update_from_f32_with_calibration(
            lookup_tables,
            num_subquantizers,
            k,
            Pq4LookupCalibration::from_env(),
        )
    }

    fn update_from_f32_with_calibration(
        &mut self,
        lookup_tables: &[f32],
        num_subquantizers: usize,
        k: usize,
        calibration: Pq4LookupCalibration,
    ) -> bool {
        let Some(expected_len) = num_subquantizers
            .checked_mul(PQ4_LUT_SIZE)
            .and_then(|value| value.checked_mul(k))
        else {
            return false;
        };
        if expected_len != lookup_tables.len() {
            return false;
        }
        if num_subquantizers.saturating_mul(u8::MAX as usize) > u16::MAX as usize {
            return false;
        }
        if !lookup_tables.iter().all(|value| value.is_finite()) {
            return false;
        }

        match calibration {
            Pq4LookupCalibration::Global => {
                if !self.update_global(lookup_tables, num_subquantizers, k, expected_len) {
                    return false;
                }
            }
            Pq4LookupCalibration::PerCluster => {
                if !self.update_per_cluster(lookup_tables, num_subquantizers, k, expected_len) {
                    return false;
                }
            }
        }

        self.num_subquantizers = num_subquantizers;
        self.k = k;
        self.calibration = calibration;
        true
    }

    fn update_global(
        &mut self,
        lookup_tables: &[f32],
        num_subquantizers: usize,
        k: usize,
        expected_len: usize,
    ) -> bool {
        let mut min_value = f32::INFINITY;
        let mut max_value = f32::NEG_INFINITY;
        for &value in lookup_tables {
            min_value = min_value.min(value);
            max_value = max_value.max(value);
        }

        let range = max_value - min_value;
        let scale = if range > 0.0 {
            range / u8::MAX as f32
        } else {
            1.0
        };

        self.data.resize(expected_len, 0);
        for cluster in 0..k {
            for subspace in 0..num_subquantizers {
                for code in 0..PQ4_LUT_SIZE {
                    let source = lookup_tables[(subspace * PQ4_LUT_SIZE + code) * k + cluster];
                    let quantized = if range > 0.0 {
                        ((source - min_value) / scale).round().clamp(0.0, 255.0) as u8
                    } else {
                        0
                    };
                    self.data[(cluster * num_subquantizers + subspace) * PQ4_LUT_SIZE + code] =
                        quantized;
                }
            }
        }

        self.scale = scale;
        self.min_value = min_value;
        self.cluster_scales.clear();
        self.cluster_min_values.clear();
        true
    }

    fn update_per_cluster(
        &mut self,
        lookup_tables: &[f32],
        num_subquantizers: usize,
        k: usize,
        expected_len: usize,
    ) -> bool {
        self.data.resize(expected_len, 0);
        self.cluster_scales.resize(k, 1.0);
        self.cluster_min_values.resize(k, 0.0);

        for cluster in 0..k {
            let mut min_value = f32::INFINITY;
            let mut max_value = f32::NEG_INFINITY;
            for subspace in 0..num_subquantizers {
                for code in 0..PQ4_LUT_SIZE {
                    let value = lookup_tables[(subspace * PQ4_LUT_SIZE + code) * k + cluster];
                    min_value = min_value.min(value);
                    max_value = max_value.max(value);
                }
            }

            let range = max_value - min_value;
            let scale = if range > 0.0 {
                range / u8::MAX as f32
            } else {
                1.0
            };
            self.cluster_scales[cluster] = scale;
            self.cluster_min_values[cluster] = min_value;

            for subspace in 0..num_subquantizers {
                for code in 0..PQ4_LUT_SIZE {
                    let source = lookup_tables[(subspace * PQ4_LUT_SIZE + code) * k + cluster];
                    let quantized = if range > 0.0 {
                        ((source - min_value) / scale).round().clamp(0.0, 255.0) as u8
                    } else {
                        0
                    };
                    self.data[(cluster * num_subquantizers + subspace) * PQ4_LUT_SIZE + code] =
                        quantized;
                }
            }
        }

        self.scale = 1.0;
        self.min_value = 0.0;
        true
    }

    fn is_compatible(&self, num_subquantizers: usize, k: usize) -> bool {
        if self.num_subquantizers != num_subquantizers || self.k != k {
            return false;
        }
        self.data.len() == k * num_subquantizers * PQ4_LUT_SIZE
    }

    #[inline]
    fn lut_ptr(&self, cluster: usize, subspace: usize) -> *const u8 {
        self.data[(cluster * self.num_subquantizers + subspace) * PQ4_LUT_SIZE..].as_ptr()
    }

    #[inline]
    fn value(&self, cluster: usize, subspace: usize, code: usize) -> u8 {
        self.data[(cluster * self.num_subquantizers + subspace) * PQ4_LUT_SIZE + code]
    }

    pub(crate) fn quantized_distance(
        &self,
        packed: &PackedPq4Codes,
        row: usize,
        cluster: usize,
    ) -> u16 {
        let block = row / PQ4_BLOCK_ROWS;
        let lane = row % PQ4_BLOCK_ROWS;
        let mut distance = 0u16;
        for pair in 0..packed.pair_count {
            let byte = packed.byte(block, pair, lane);
            let left_subspace = pair * 2;
            distance += self.value(cluster, left_subspace, (byte & 0x0f) as usize) as u16;
            let right_subspace = left_subspace + 1;
            if right_subspace < packed.num_subquantizers {
                distance += self.value(cluster, right_subspace, (byte >> 4) as usize) as u16;
            }
        }
        distance
    }

    #[allow(dead_code)]
    pub(crate) fn approximate_distance(&self, quantized_sum: u16) -> f32 {
        quantized_sum as f32 * self.scale + self.num_subquantizers as f32 * self.min_value
    }

    #[inline]
    pub(crate) fn approximate_distance_for_cluster(
        &self,
        cluster: usize,
        quantized_sum: u16,
    ) -> f32 {
        match self.calibration {
            Pq4LookupCalibration::Global => self.approximate_distance(quantized_sum),
            Pq4LookupCalibration::PerCluster => {
                quantized_sum as f32 * self.cluster_scales[cluster]
                    + self.num_subquantizers as f32 * self.cluster_min_values[cluster]
            }
        }
    }
}

pub(crate) fn pq4_fastscan_enabled() -> bool {
    matches!(
        env::var("CLOSTERA_PQ4_FASTSCAN")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .replace('-', "")
            .replace('_', "")
            .as_str(),
        "1" | "true" | "yes" | "on" | "fastscan" | "auto"
    )
}

#[cfg(test)]
pub(crate) fn assign_pq4_lookup(
    packed: &PackedPq4Codes,
    lookup_tables: &[f32],
    k: usize,
) -> (Vec<usize>, Vec<f32>) {
    let rows = packed.rows;
    let mut labels = vec![0usize; rows];
    let mut distances = vec![0.0f32; rows];
    assign_pq4_lookup_into(packed, lookup_tables, k, &mut labels, &mut distances);
    (labels, distances)
}

pub(crate) fn assign_pq4_lookup_into(
    packed: &PackedPq4Codes,
    lookup_tables: &[f32],
    k: usize,
    labels: &mut [usize],
    distances: &mut [f32],
) {
    debug_assert_eq!(labels.len(), packed.rows);
    debug_assert_eq!(distances.len(), packed.rows);
    let num_subquantizers = packed.num_subquantizers;
    let pair_count = packed.pair_count;

    labels
        .par_chunks_mut(PQ4_TASK_ROWS)
        .zip(distances.par_chunks_mut(PQ4_TASK_ROWS))
        .enumerate()
        .for_each(|(task_idx, (label_task, distance_task))| {
            let first_block = task_idx * PQ4_TASK_BLOCKS;
            for local_block in 0..label_task.len().div_ceil(PQ4_BLOCK_ROWS) {
                let block = first_block + local_block;
                let lane_start = local_block * PQ4_BLOCK_ROWS;
                let lane_stop = (lane_start + PQ4_BLOCK_ROWS).min(label_task.len());
                let label_block = &mut label_task[lane_start..lane_stop];
                let distance_block = &mut distance_task[lane_start..lane_stop];
                for lane in 0..label_block.len() {
                    let mut best_cluster = 0usize;
                    let mut best_distance = f32::INFINITY;
                    for cluster in 0..k {
                        let mut distance = 0.0f32;
                        for pair in 0..pair_count {
                            let byte = packed.byte(block, pair, lane);
                            let left_subspace = pair * 2;
                            let left_code = (byte & 0x0f) as usize;
                            let left_offset = (left_subspace * 16 + left_code) * k + cluster;
                            distance += lookup_tables[left_offset];

                            let right_subspace = left_subspace + 1;
                            if right_subspace < num_subquantizers {
                                let right_code = (byte >> 4) as usize;
                                let right_offset = (right_subspace * 16 + right_code) * k + cluster;
                                distance += lookup_tables[right_offset];
                            }
                        }
                        if distance < best_distance {
                            best_distance = distance;
                            best_cluster = cluster;
                        }
                    }
                    label_block[lane] = best_cluster;
                    distance_block[lane] = best_distance;
                }
            }
        });
}

pub(crate) fn assign_pq4_lookup_quantized_reusing_into(
    packed: &PackedPq4Codes,
    lookup_tables: &[f32],
    k: usize,
    quantized: &mut QuantizedPq4LookupTables,
    labels: &mut [usize],
    distances: &mut [f32],
) -> Option<()> {
    quantized
        .update_from_f32(lookup_tables, packed.num_subquantizers, k)
        .then_some(())?;
    let scan_cluster = selected_pq4_scan_cluster();
    assign_pq4_lookup_quantized_with_scan(
        packed,
        quantized,
        lookup_tables,
        k,
        scan_cluster,
        labels,
        distances,
    );
    Some(())
}

pub(crate) type Pq4ScanClusterFn =
    unsafe fn(&PackedPq4Codes, &QuantizedPq4LookupTables, usize, usize, &mut [u16; PQ4_BLOCK_ROWS]);

pub(crate) fn selected_pq4_scan_cluster() -> Pq4ScanClusterFn {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let runtime = simd_runtime_label();
        if runtime == "avx512" && std::arch::is_x86_feature_detected!("avx512bw") {
            return pq4_scan_cluster_avx512;
        }
        if matches!(runtime, "avx2" | "avx512") && std::arch::is_x86_feature_detected!("avx2") {
            return pq4_scan_cluster_avx2;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if simd_runtime_label() == "neon" {
            return pq4_scan_cluster_neon;
        }
    }

    pq4_scan_cluster_scalar
}

#[cfg(test)]
fn assign_pq4_lookup_quantized_with_scan_alloc(
    packed: &PackedPq4Codes,
    quantized: &QuantizedPq4LookupTables,
    lookup_tables: &[f32],
    k: usize,
    scan_cluster: Pq4ScanClusterFn,
) -> (Vec<usize>, Vec<f32>) {
    let rows = packed.rows;
    let mut labels = vec![0usize; rows];
    let mut distances = vec![0.0f32; rows];
    assign_pq4_lookup_quantized_with_scan(
        packed,
        quantized,
        lookup_tables,
        k,
        scan_cluster,
        &mut labels,
        &mut distances,
    );
    (labels, distances)
}

fn assign_pq4_lookup_quantized_with_scan(
    packed: &PackedPq4Codes,
    quantized: &QuantizedPq4LookupTables,
    lookup_tables: &[f32],
    k: usize,
    scan_cluster: Pq4ScanClusterFn,
    labels: &mut [usize],
    distances: &mut [f32],
) {
    debug_assert_eq!(quantized.k, k);
    debug_assert!(quantized.is_compatible(packed.num_subquantizers, k));
    debug_assert_eq!(labels.len(), packed.rows);
    debug_assert_eq!(distances.len(), packed.rows);

    if quantized.calibration == Pq4LookupCalibration::Global {
        assign_pq4_lookup_quantized_global_with_scan(
            packed,
            quantized,
            lookup_tables,
            k,
            scan_cluster,
            labels,
            distances,
        );
        return;
    }

    labels
        .par_chunks_mut(PQ4_TASK_ROWS)
        .zip(distances.par_chunks_mut(PQ4_TASK_ROWS))
        .enumerate()
        .for_each(|(task_idx, (label_task, distance_task))| {
            let mut best_scores = [f32::INFINITY; PQ4_BLOCK_ROWS];
            let mut best_labels = [0usize; PQ4_BLOCK_ROWS];
            let mut scores = [0u16; PQ4_BLOCK_ROWS];
            let first_block = task_idx * PQ4_TASK_BLOCKS;
            for local_block in 0..label_task.len().div_ceil(PQ4_BLOCK_ROWS) {
                let block = first_block + local_block;
                let lane_start = local_block * PQ4_BLOCK_ROWS;
                let lane_stop = (lane_start + PQ4_BLOCK_ROWS).min(label_task.len());
                let label_block = &mut label_task[lane_start..lane_stop];
                let distance_block = &mut distance_task[lane_start..lane_stop];
                best_scores[..label_block.len()].fill(f32::INFINITY);
                best_labels[..label_block.len()].fill(0);

                for cluster in 0..k {
                    unsafe {
                        scan_cluster(packed, quantized, block, cluster, &mut scores);
                    }
                    for lane in 0..label_block.len() {
                        let score =
                            quantized.approximate_distance_for_cluster(cluster, scores[lane]);
                        if score < best_scores[lane] {
                            best_scores[lane] = score;
                            best_labels[lane] = cluster;
                        }
                    }
                }
                for lane in 0..label_block.len() {
                    let row = block * PQ4_BLOCK_ROWS + lane;
                    let cluster = best_labels[lane];
                    label_block[lane] = cluster;
                    distance_block[lane] =
                        exact_lookup_distance(packed, lookup_tables, k, row, cluster);
                }
            }
        });
}

fn assign_pq4_lookup_quantized_global_with_scan(
    packed: &PackedPq4Codes,
    quantized: &QuantizedPq4LookupTables,
    lookup_tables: &[f32],
    k: usize,
    scan_cluster: Pq4ScanClusterFn,
    labels: &mut [usize],
    distances: &mut [f32],
) {
    labels
        .par_chunks_mut(PQ4_TASK_ROWS)
        .zip(distances.par_chunks_mut(PQ4_TASK_ROWS))
        .enumerate()
        .for_each(|(task_idx, (label_task, distance_task))| {
            let mut best_scores = [u16::MAX; PQ4_BLOCK_ROWS];
            let mut best_labels = [0usize; PQ4_BLOCK_ROWS];
            let mut scores = [0u16; PQ4_BLOCK_ROWS];
            let first_block = task_idx * PQ4_TASK_BLOCKS;
            for local_block in 0..label_task.len().div_ceil(PQ4_BLOCK_ROWS) {
                let block = first_block + local_block;
                let lane_start = local_block * PQ4_BLOCK_ROWS;
                let lane_stop = (lane_start + PQ4_BLOCK_ROWS).min(label_task.len());
                let label_block = &mut label_task[lane_start..lane_stop];
                let distance_block = &mut distance_task[lane_start..lane_stop];
                best_scores[..label_block.len()].fill(u16::MAX);
                best_labels[..label_block.len()].fill(0);

                for cluster in 0..k {
                    unsafe {
                        scan_cluster(packed, quantized, block, cluster, &mut scores);
                    }
                    for lane in 0..label_block.len() {
                        let score = scores[lane];
                        if score < best_scores[lane] {
                            best_scores[lane] = score;
                            best_labels[lane] = cluster;
                        }
                    }
                }
                for lane in 0..label_block.len() {
                    let row = block * PQ4_BLOCK_ROWS + lane;
                    let cluster = best_labels[lane];
                    label_block[lane] = cluster;
                    distance_block[lane] =
                        exact_lookup_distance(packed, lookup_tables, k, row, cluster);
                }
            }
        });
}

#[inline]
fn exact_lookup_distance(
    packed: &PackedPq4Codes,
    lookup_tables: &[f32],
    k: usize,
    row: usize,
    cluster: usize,
) -> f32 {
    let block = row / PQ4_BLOCK_ROWS;
    let lane = row % PQ4_BLOCK_ROWS;
    let mut distance = 0.0f32;
    for pair in 0..packed.pair_count {
        let byte = packed.byte(block, pair, lane);
        let left_subspace = pair * 2;
        let left_code = (byte & 0x0f) as usize;
        distance += lookup_tables[(left_subspace * PQ4_LUT_SIZE + left_code) * k + cluster];
        let right_subspace = left_subspace + 1;
        if right_subspace < packed.num_subquantizers {
            let right_code = (byte >> 4) as usize;
            distance += lookup_tables[(right_subspace * PQ4_LUT_SIZE + right_code) * k + cluster];
        }
    }
    distance
}

unsafe fn pq4_scan_cluster_scalar(
    packed: &PackedPq4Codes,
    quantized: &QuantizedPq4LookupTables,
    block: usize,
    cluster: usize,
    scores: &mut [u16; PQ4_BLOCK_ROWS],
) {
    for (lane, score) in scores.iter_mut().enumerate() {
        let row = block * PQ4_BLOCK_ROWS + lane;
        *score = if row < packed.rows {
            quantized.quantized_distance(packed, row, cluster)
        } else {
            u16::MAX
        };
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn pq4_scan_cluster_avx2(
    packed: &PackedPq4Codes,
    quantized: &QuantizedPq4LookupTables,
    block: usize,
    cluster: usize,
    scores: &mut [u16; PQ4_BLOCK_ROWS],
) {
    use std::arch::x86_64::*;

    let mask = _mm256_set1_epi8(0x0f);
    let mut acc_lo = _mm256_setzero_si256();
    let mut acc_hi = _mm256_setzero_si256();

    for pair in 0..packed.pair_count {
        let codes = _mm256_loadu_si256(packed.block_pair_ptr(block, pair) as *const __m256i);
        let low_codes = _mm256_and_si256(codes, mask);
        let high_codes = _mm256_and_si256(_mm256_srli_epi16(codes, 4), mask);

        let left_subspace = pair * 2;
        accumulate_avx2(
            quantized.lut_ptr(cluster, left_subspace),
            low_codes,
            &mut acc_lo,
            &mut acc_hi,
        );

        let right_subspace = left_subspace + 1;
        if right_subspace < packed.num_subquantizers {
            accumulate_avx2(
                quantized.lut_ptr(cluster, right_subspace),
                high_codes,
                &mut acc_lo,
                &mut acc_hi,
            );
        }
    }

    _mm256_storeu_si256(scores.as_mut_ptr() as *mut __m256i, acc_lo);
    _mm256_storeu_si256(scores.as_mut_ptr().add(16) as *mut __m256i, acc_hi);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_avx2(
    lut_ptr: *const u8,
    codes: std::arch::x86_64::__m256i,
    acc_lo: &mut std::arch::x86_64::__m256i,
    acc_hi: &mut std::arch::x86_64::__m256i,
) {
    use std::arch::x86_64::*;

    let lut128 = _mm_loadu_si128(lut_ptr as *const __m128i);
    let lut = _mm256_broadcastsi128_si256(lut128);
    let values = _mm256_shuffle_epi8(lut, codes);
    let lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(values));
    let hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(values));
    *acc_lo = _mm256_add_epi16(*acc_lo, lo);
    *acc_hi = _mm256_add_epi16(*acc_hi, hi);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn pq4_scan_cluster_avx512(
    packed: &PackedPq4Codes,
    quantized: &QuantizedPq4LookupTables,
    block: usize,
    cluster: usize,
    scores: &mut [u16; PQ4_BLOCK_ROWS],
) {
    use std::arch::x86_64::*;

    let mask = _mm512_set1_epi8(0x0f);
    let mut acc = _mm512_setzero_si512();

    for pair in 0..packed.pair_count {
        let codes = _mm512_maskz_loadu_epi8(
            0xffff_ffffu64,
            packed.block_pair_ptr(block, pair) as *const i8,
        );
        let low_codes = _mm512_and_si512(codes, mask);
        let high_codes = _mm512_and_si512(_mm512_srli_epi16(codes, 4), mask);

        let left_subspace = pair * 2;
        acc = _mm512_add_epi16(
            acc,
            shuffle_lookup_u8_to_u16_avx512(quantized.lut_ptr(cluster, left_subspace), low_codes),
        );

        let right_subspace = left_subspace + 1;
        if right_subspace < packed.num_subquantizers {
            acc = _mm512_add_epi16(
                acc,
                shuffle_lookup_u8_to_u16_avx512(
                    quantized.lut_ptr(cluster, right_subspace),
                    high_codes,
                ),
            );
        }
    }

    _mm512_storeu_si512(scores.as_mut_ptr() as *mut __m512i, acc);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn shuffle_lookup_u8_to_u16_avx512(
    lut_ptr: *const u8,
    codes: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;

    let lut128 = _mm_loadu_si128(lut_ptr as *const __m128i);
    let lut = _mm512_broadcast_i32x4(lut128);
    let values = _mm512_shuffle_epi8(lut, codes);
    _mm512_cvtepu8_epi16(_mm512_castsi512_si256(values))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pq4_scan_cluster_neon(
    packed: &PackedPq4Codes,
    quantized: &QuantizedPq4LookupTables,
    block: usize,
    cluster: usize,
    scores: &mut [u16; PQ4_BLOCK_ROWS],
) {
    use std::arch::aarch64::*;

    let mask = vdupq_n_u8(0x0f);
    let mut acc0 = vdupq_n_u16(0);
    let mut acc1 = vdupq_n_u16(0);
    let mut acc2 = vdupq_n_u16(0);
    let mut acc3 = vdupq_n_u16(0);

    for pair in 0..packed.pair_count {
        let left_subspace = pair * 2;
        accumulate_neon(
            packed.block_pair_ptr(block, pair),
            quantized.lut_ptr(cluster, left_subspace),
            mask,
            false,
            &mut acc0,
            &mut acc1,
            &mut acc2,
            &mut acc3,
        );

        let right_subspace = left_subspace + 1;
        if right_subspace < packed.num_subquantizers {
            accumulate_neon(
                packed.block_pair_ptr(block, pair),
                quantized.lut_ptr(cluster, right_subspace),
                mask,
                true,
                &mut acc0,
                &mut acc1,
                &mut acc2,
                &mut acc3,
            );
        }
    }

    vst1q_u16(scores.as_mut_ptr(), acc0);
    vst1q_u16(scores.as_mut_ptr().add(8), acc1);
    vst1q_u16(scores.as_mut_ptr().add(16), acc2);
    vst1q_u16(scores.as_mut_ptr().add(24), acc3);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn accumulate_neon(
    codes_ptr: *const u8,
    lut_ptr: *const u8,
    mask: std::arch::aarch64::uint8x16_t,
    high_nibble: bool,
    acc0: &mut std::arch::aarch64::uint16x8_t,
    acc1: &mut std::arch::aarch64::uint16x8_t,
    acc2: &mut std::arch::aarch64::uint16x8_t,
    acc3: &mut std::arch::aarch64::uint16x8_t,
) {
    use std::arch::aarch64::*;

    let table = vld1q_u8(lut_ptr);
    let codes_a = vld1q_u8(codes_ptr);
    let codes_b = vld1q_u8(codes_ptr.add(16));
    let indexes_a = if high_nibble {
        vandq_u8(vshrq_n_u8(codes_a, 4), mask)
    } else {
        vandq_u8(codes_a, mask)
    };
    let indexes_b = if high_nibble {
        vandq_u8(vshrq_n_u8(codes_b, 4), mask)
    } else {
        vandq_u8(codes_b, mask)
    };
    let values_a = vqtbl1q_u8(table, indexes_a);
    let values_b = vqtbl1q_u8(table, indexes_b);
    *acc0 = vaddq_u16(*acc0, vmovl_u8(vget_low_u8(values_a)));
    *acc1 = vaddq_u16(*acc1, vmovl_u8(vget_high_u8(values_a)));
    *acc2 = vaddq_u16(*acc2, vmovl_u8(vget_low_u8(values_b)));
    *acc3 = vaddq_u16(*acc3, vmovl_u8(vget_high_u8(values_b)));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_assign(
        codes: &[u8],
        lookup_tables: &[f32],
        rows: usize,
        num_subquantizers: usize,
        k: usize,
    ) -> (Vec<usize>, Vec<f32>) {
        let mut labels = vec![0usize; rows];
        let mut distances = vec![0.0f32; rows];
        for row in 0..rows {
            let code_row = &codes[row * num_subquantizers..(row + 1) * num_subquantizers];
            let mut best_cluster = 0usize;
            let mut best_distance = f32::INFINITY;
            for cluster in 0..k {
                let mut distance = 0.0f32;
                for subspace in 0..num_subquantizers {
                    let code = code_row[subspace] as usize;
                    distance += lookup_tables[(subspace * 16 + code) * k + cluster];
                }
                if distance < best_distance {
                    best_distance = distance;
                    best_cluster = cluster;
                }
            }
            labels[row] = best_cluster;
            distances[row] = best_distance;
        }
        (labels, distances)
    }

    #[test]
    fn pack_round_trips_odd_and_partial_blocks() {
        let rows = 35;
        let num_subquantizers = 5;
        let codes: Vec<u8> = (0..rows * num_subquantizers)
            .map(|idx| (idx % 16) as u8)
            .collect();
        let packed = PackedPq4Codes::pack(&codes, rows, num_subquantizers).unwrap();
        assert_eq!(packed.rows(), rows);
        assert_eq!(packed.num_subquantizers(), num_subquantizers);
        for row in 0..rows {
            for subspace in 0..num_subquantizers {
                assert_eq!(
                    packed.code_at(row, subspace),
                    codes[row * num_subquantizers + subspace]
                );
            }
        }
    }

    #[test]
    fn pack_rejects_non_pq4_codes() {
        let error = PackedPq4Codes::pack(&[0, 1, 16, 3], 2, 2).unwrap_err();
        assert!(error.to_string().contains("PQ4"));
    }

    #[test]
    fn packed_lookup_assignment_matches_scalar_reference() {
        let rows = 43;
        let num_subquantizers = 7;
        let k = 6;
        let codes: Vec<u8> = (0..rows * num_subquantizers)
            .map(|idx| ((idx * 7 + 3) % 16) as u8)
            .collect();
        let lookup_tables: Vec<f32> = (0..num_subquantizers * 16 * k)
            .map(|idx| ((idx * 13 + 5) % 97) as f32 * 0.25)
            .collect();

        let packed = PackedPq4Codes::pack(&codes, rows, num_subquantizers).unwrap();
        assert_eq!(
            assign_pq4_lookup(&packed, &lookup_tables, k),
            scalar_assign(&codes, &lookup_tables, rows, num_subquantizers, k)
        );
    }

    #[test]
    fn quantized_fastscan_matches_exact_for_u8_lut_values() {
        let rows = 49;
        let num_subquantizers = 8;
        let k = 11;
        let codes: Vec<u8> = (0..rows * num_subquantizers)
            .map(|idx| ((idx * 5 + 11) % 16) as u8)
            .collect();
        let lookup_tables: Vec<f32> = (0..num_subquantizers * 16 * k)
            .map(|idx| (idx % 256) as f32)
            .collect();
        let packed = PackedPq4Codes::pack(&codes, rows, num_subquantizers).unwrap();
        let quantized =
            QuantizedPq4LookupTables::from_f32(&lookup_tables, num_subquantizers, k).unwrap();

        assert_eq!(
            assign_pq4_lookup_quantized_with_scan_alloc(
                &packed,
                &quantized,
                &lookup_tables,
                k,
                pq4_scan_cluster_scalar,
            ),
            assign_pq4_lookup(&packed, &lookup_tables, k)
        );
    }

    #[test]
    fn per_cluster_quantized_calibration_uses_cluster_scales_for_ordering() {
        let rows = 37;
        let num_subquantizers = 6;
        let k = 9;
        let codes: Vec<u8> = (0..rows * num_subquantizers)
            .map(|idx| ((idx * 7 + 4) % 16) as u8)
            .collect();
        let lookup_tables: Vec<f32> = (0..num_subquantizers * 16 * k)
            .map(|idx| {
                let cluster = idx % k;
                let base = (cluster * 19) as f32;
                base + ((idx * 13 + 5) % 257) as f32 / (cluster + 1) as f32
            })
            .collect();
        let packed = PackedPq4Codes::pack(&codes, rows, num_subquantizers).unwrap();
        let mut quantized = QuantizedPq4LookupTables::new();
        assert!(quantized.update_from_f32_with_calibration(
            &lookup_tables,
            num_subquantizers,
            k,
            Pq4LookupCalibration::PerCluster,
        ));

        let actual = assign_pq4_lookup_quantized_with_scan_alloc(
            &packed,
            &quantized,
            &lookup_tables,
            k,
            pq4_scan_cluster_scalar,
        );
        let mut expected_labels = vec![0usize; rows];
        let mut expected_distances = vec![0.0f32; rows];
        for row in 0..rows {
            let mut best_cluster = 0usize;
            let mut best_score = f32::INFINITY;
            for cluster in 0..k {
                let sum = quantized.quantized_distance(&packed, row, cluster);
                let score = quantized.approximate_distance_for_cluster(cluster, sum);
                if score < best_score {
                    best_score = score;
                    best_cluster = cluster;
                }
            }
            expected_labels[row] = best_cluster;
            expected_distances[row] =
                exact_lookup_distance(&packed, &lookup_tables, k, row, best_cluster);
        }

        assert_eq!(actual, (expected_labels, expected_distances));
    }

    #[test]
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    fn x86_quantized_shuffle_kernels_match_scalar() {
        let rows = 64;
        let num_subquantizers = 9;
        let k = 13;
        let codes: Vec<u8> = (0..rows * num_subquantizers)
            .map(|idx| ((idx * 3 + 1) % 16) as u8)
            .collect();
        let lookup_tables: Vec<f32> = (0..num_subquantizers * 16 * k)
            .map(|idx| (idx % 256) as f32)
            .collect();
        let packed = PackedPq4Codes::pack(&codes, rows, num_subquantizers).unwrap();
        let quantized =
            QuantizedPq4LookupTables::from_f32(&lookup_tables, num_subquantizers, k).unwrap();
        let expected = assign_pq4_lookup_quantized_with_scan_alloc(
            &packed,
            &quantized,
            &lookup_tables,
            k,
            pq4_scan_cluster_scalar,
        );

        if std::arch::is_x86_feature_detected!("avx2") {
            assert_eq!(
                assign_pq4_lookup_quantized_with_scan_alloc(
                    &packed,
                    &quantized,
                    &lookup_tables,
                    k,
                    pq4_scan_cluster_avx2,
                ),
                expected
            );
        }

        if std::arch::is_x86_feature_detected!("avx512bw") {
            assert_eq!(
                assign_pq4_lookup_quantized_with_scan_alloc(
                    &packed,
                    &quantized,
                    &lookup_tables,
                    k,
                    pq4_scan_cluster_avx512,
                ),
                expected
            );
        }
    }
}
