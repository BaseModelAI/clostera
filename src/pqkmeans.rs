use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ndarray::{Array2, Array3, ArrayView1, ArrayView2, ArrayView3};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::error::{Result, invalid_argument};
use crate::math::argmin_slice;
use crate::simd::{scaled_add_assign, select_lookup_min};

#[derive(Clone, Copy, Debug, PartialEq)]
struct DistanceCandidate {
    distance: f32,
    row_idx: usize,
}

impl Eq for DistanceCandidate {}

impl Ord for DistanceCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| other.row_idx.cmp(&self.row_idx))
    }
}

impl PartialOrd for DistanceCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Debug, Default)]
struct FitProfile {
    enabled: bool,
    init_seconds: Duration,
    assign_total_seconds: Duration,
    assign_build_lookup_seconds: Duration,
    assign_eval_seconds: Duration,
    update_total_seconds: Duration,
    update_counts_seconds: Duration,
    update_vote_seconds: Duration,
    update_reseed_seconds: Duration,
}

impl FitProfile {
    fn from_env() -> Self {
        let enabled = std::env::var_os("CLOSTERA_PROFILE_CLUSTER").is_some();
        Self {
            enabled,
            ..Self::default()
        }
    }

    fn add_duration(slot: &mut Duration, start: Instant) {
        *slot += start.elapsed();
    }

    fn emit(&self, rows: usize, k: usize, iterations: usize) {
        if !self.enabled {
            return;
        }
        eprintln!(
            "clostera_profile rows={rows} k={k} iterations={iterations} init_s={:.6} assign_total_s={:.6} assign_build_lookup_s={:.6} assign_eval_s={:.6} update_total_s={:.6} update_counts_s={:.6} update_vote_s={:.6} update_reseed_s={:.6}",
            self.init_seconds.as_secs_f64(),
            self.assign_total_seconds.as_secs_f64(),
            self.assign_build_lookup_seconds.as_secs_f64(),
            self.assign_eval_seconds.as_secs_f64(),
            self.update_total_seconds.as_secs_f64(),
            self.update_counts_seconds.as_secs_f64(),
            self.update_vote_seconds.as_secs_f64(),
            self.update_reseed_seconds.as_secs_f64(),
        );
    }
}

#[derive(Clone, Debug)]
pub struct PqKMeans {
    codewords: Array3<f32>,
    codeword_distances: Arc<[f32]>,
    num_subquantizers: usize,
    codebook_size: usize,
    k: usize,
    iterations: usize,
    seed: u64,
    verbose: bool,
    lookup_table_bytes: usize,
    cluster_centers: Option<Array2<u8>>,
    labels: Vec<usize>,
    inertia_history: Vec<f64>,
}

impl PqKMeans {
    pub fn new(
        codewords: Array3<f32>,
        k: usize,
        iterations: usize,
        seed: u64,
        verbose: bool,
        lookup_table_bytes: usize,
    ) -> Result<Self> {
        let codeword_distances = Arc::<[f32]>::from(compute_codeword_distances(codewords.view()));
        Self::with_codeword_distances(
            codewords,
            codeword_distances,
            k,
            iterations,
            seed,
            verbose,
            lookup_table_bytes,
        )
    }

    pub(crate) fn with_codeword_distances(
        codewords: Array3<f32>,
        codeword_distances: Arc<[f32]>,
        k: usize,
        iterations: usize,
        seed: u64,
        verbose: bool,
        lookup_table_bytes: usize,
    ) -> Result<Self> {
        let (m, ks, ds) = codewords.dim();
        if m == 0 || ks == 0 || ds == 0 {
            return Err(invalid_argument("codewords must have shape (M, Ks, Ds)"));
        }
        if ks > 256 {
            return Err(invalid_argument("codebook_size above 256 is not supported"));
        }
        if k == 0 {
            return Err(invalid_argument("k must be greater than zero"));
        }
        if iterations == 0 {
            return Err(invalid_argument("iterations must be greater than zero"));
        }

        Ok(Self {
            codewords,
            codeword_distances,
            num_subquantizers: m,
            codebook_size: ks,
            k,
            iterations,
            seed,
            verbose,
            lookup_table_bytes,
            cluster_centers: None,
            labels: Vec::new(),
            inertia_history: Vec::new(),
        })
    }

    pub fn fit(&mut self, codes: ArrayView2<'_, u8>) -> Result<()> {
        self.validate_codes(codes)?;
        if codes.nrows() < self.k {
            return Err(invalid_argument("number of rows must be at least k"));
        }

        let codes_slice = codes
            .as_slice()
            .ok_or_else(|| invalid_argument("code matrix must be C-contiguous"))?;
        let mut profile = FitProfile::from_env();
        let profile_start = Instant::now();
        let mut centers = self.initialize_centers(codes_slice, codes.nrows())?;
        if profile.enabled {
            FitProfile::add_duration(&mut profile.init_seconds, profile_start);
        }
        self.inertia_history.clear();

        for iteration in 0..self.iterations {
            let (labels, distances) = self.assign_codes(codes, centers.view(), &mut profile)?;
            let inertia =
                distances.iter().copied().map(f64::from).sum::<f64>() / codes.nrows() as f64;
            self.labels = labels;
            self.inertia_history.push(inertia);

            if self.verbose {
                eprintln!("iteration={} inertia={:.6}", iteration, inertia);
            }

            if iteration + 1 != self.iterations {
                centers = self.update_centers(
                    codes,
                    &self.labels,
                    &distances,
                    centers.view(),
                    &mut profile,
                )?;
            }
        }

        self.cluster_centers = Some(centers);
        profile.emit(codes.nrows(), self.k, self.iterations);
        Ok(())
    }

    pub fn predict(&self, codes: ArrayView2<'_, u8>) -> Result<Vec<usize>> {
        self.validate_codes(codes)?;
        let centers = self
            .cluster_centers
            .as_ref()
            .ok_or_else(|| invalid_argument("cluster centers are not initialized"))?;
        let mut profile = FitProfile::default();
        let (labels, _) = self.assign_codes(codes, centers.view(), &mut profile)?;
        Ok(labels)
    }

    pub fn set_cluster_centers(&mut self, centers: Array2<u8>) -> Result<()> {
        if centers.nrows() != self.k || centers.ncols() != self.num_subquantizers {
            return Err(invalid_argument(
                "cluster center shape does not match the model",
            ));
        }
        self.cluster_centers = Some(centers);
        Ok(())
    }

    pub fn cluster_centers(&self) -> Result<&Array2<u8>> {
        self.cluster_centers
            .as_ref()
            .ok_or_else(|| invalid_argument("cluster centers are not initialized"))
    }

    pub fn labels(&self) -> &[usize] {
        &self.labels
    }

    pub fn inertia_history(&self) -> &[f64] {
        &self.inertia_history
    }

    pub fn codewords(&self) -> &Array3<f32> {
        &self.codewords
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn iterations(&self) -> usize {
        self.iterations
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn verbose(&self) -> bool {
        self.verbose
    }

    pub fn lookup_table_bytes(&self) -> usize {
        self.lookup_table_bytes
    }

    fn validate_codes(&self, codes: ArrayView2<'_, u8>) -> Result<()> {
        if codes.ncols() != self.num_subquantizers {
            return Err(invalid_argument(
                "code dimensionality does not match codewords",
            ));
        }
        Ok(())
    }

    fn initialize_centers(&self, codes: &[u8], rows: usize) -> Result<Array2<u8>> {
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        let mut candidate_indices: Vec<usize> = (0..rows).collect();
        candidate_indices.shuffle(&mut rng);

        let first = candidate_indices[0];
        let mut selected = vec![first];
        let mut min_distances = vec![f32::INFINITY; rows];
        min_distances[first] = -1.0;

        let first_lookup =
            self.build_center_lookup(row_slice(codes, first, self.num_subquantizers));
        self.update_min_distances(codes, &first_lookup, &mut min_distances);
        for _ in 1..self.k {
            let next = min_distances
                .iter()
                .enumerate()
                .max_by(|(_, left), (_, right)| {
                    left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(row_idx, _)| row_idx)
                .ok_or_else(|| invalid_argument("failed to choose an initial cluster center"))?;
            selected.push(next);
            min_distances[next] = -1.0;
            let center_lookup =
                self.build_center_lookup(row_slice(codes, next, self.num_subquantizers));
            self.update_min_distances(codes, &center_lookup, &mut min_distances);
        }

        let mut centers = Array2::<u8>::zeros((self.k, self.num_subquantizers));
        for (center_idx, row_idx) in selected.into_iter().enumerate() {
            centers
                .row_mut(center_idx)
                .assign(&ArrayView1::from(row_slice(
                    codes,
                    row_idx,
                    self.num_subquantizers,
                )));
        }
        Ok(centers)
    }

    fn build_center_lookup(&self, center: &[u8]) -> Vec<f32> {
        let mut lookup = vec![0.0f32; self.num_subquantizers * self.codebook_size];
        for subspace in 0..self.num_subquantizers {
            let center_code = center[subspace] as usize;
            let target_start = subspace * self.codebook_size;
            for query_code in 0..self.codebook_size {
                lookup[target_start + query_code] = self.codeword_distances
                    [distance_index(subspace, query_code, center_code, self.codebook_size)];
            }
        }
        lookup
    }

    fn update_min_distances(&self, codes: &[u8], center_lookup: &[f32], min_distances: &mut [f32]) {
        min_distances
            .par_iter_mut()
            .enumerate()
            .for_each(|(row_idx, best_distance)| {
                if *best_distance < 0.0 {
                    return;
                }
                let code = row_slice(codes, row_idx, self.num_subquantizers);
                let mut distance = 0.0;
                for subspace in 0..self.num_subquantizers {
                    distance +=
                        center_lookup[subspace * self.codebook_size + code[subspace] as usize];
                }
                if distance < *best_distance {
                    *best_distance = distance;
                }
            });
    }

    fn assign_codes(
        &self,
        codes: ArrayView2<'_, u8>,
        centers: ArrayView2<'_, u8>,
        profile: &mut FitProfile,
    ) -> Result<(Vec<usize>, Vec<f32>)> {
        let code_slice = codes
            .as_slice()
            .ok_or_else(|| invalid_argument("code matrix must be C-contiguous"))?;
        let center_slice = centers
            .as_slice()
            .ok_or_else(|| invalid_argument("cluster centers must be C-contiguous"))?;
        let assign_start = profile.enabled.then(Instant::now);
        let build_lookup_start = profile.enabled.then(Instant::now);
        if let Some(lookup_tables) = self.build_lookup_tables(center_slice) {
            if let Some(start) = build_lookup_start {
                FitProfile::add_duration(&mut profile.assign_build_lookup_seconds, start);
            }
            let eval_start = profile.enabled.then(Instant::now);
            let result = assign_with_lookup(
                code_slice,
                &lookup_tables,
                codes.nrows(),
                self.num_subquantizers,
                self.codebook_size,
                self.k,
            );
            if let Some(start) = eval_start {
                FitProfile::add_duration(&mut profile.assign_eval_seconds, start);
            }
            if let Some(start) = assign_start {
                FitProfile::add_duration(&mut profile.assign_total_seconds, start);
            }
            Ok(result)
        } else {
            if let Some(start) = build_lookup_start {
                FitProfile::add_duration(&mut profile.assign_build_lookup_seconds, start);
            }
            let eval_start = profile.enabled.then(Instant::now);
            let result = assign_direct(
                code_slice,
                center_slice,
                &self.codeword_distances,
                codes.nrows(),
                self.num_subquantizers,
                self.codebook_size,
                self.k,
            );
            if let Some(start) = eval_start {
                FitProfile::add_duration(&mut profile.assign_eval_seconds, start);
            }
            if let Some(start) = assign_start {
                FitProfile::add_duration(&mut profile.assign_total_seconds, start);
            }
            Ok(result)
        }
    }

    fn build_lookup_tables(&self, centers: &[u8]) -> Option<Vec<f32>> {
        let bytes = self
            .num_subquantizers
            .checked_mul(self.codebook_size)?
            .checked_mul(self.k)?
            .checked_mul(std::mem::size_of::<f32>())?;
        if bytes > self.lookup_table_bytes {
            return None;
        }

        let mut lookup_tables = vec![0f32; self.num_subquantizers * self.codebook_size * self.k];
        for subspace in 0..self.num_subquantizers {
            for query_code in 0..self.codebook_size {
                let target_offset = (subspace * self.codebook_size + query_code) * self.k;
                for cluster in 0..self.k {
                    let center_code = centers[cluster * self.num_subquantizers + subspace] as usize;
                    lookup_tables[target_offset + cluster] = self.codeword_distances
                        [distance_index(subspace, query_code, center_code, self.codebook_size)];
                }
            }
        }
        Some(lookup_tables)
    }

    fn update_centers(
        &self,
        codes: ArrayView2<'_, u8>,
        labels: &[usize],
        distances: &[f32],
        previous_centers: ArrayView2<'_, u8>,
        profile: &mut FitProfile,
    ) -> Result<Array2<u8>> {
        let code_slice = codes
            .as_slice()
            .ok_or_else(|| invalid_argument("code matrix must be C-contiguous"))?;
        let update_start = profile.enabled.then(Instant::now);
        let mut centers = previous_centers.to_owned();
        let mut cluster_sizes = vec![0usize; self.k];
        for &label in labels {
            cluster_sizes[label] += 1;
        }

        let count_start = profile.enabled.then(Instant::now);
        let counts_stride = self.num_subquantizers * self.codebook_size;
        let mut counts = vec![0u32; self.k * counts_stride];
        for (row_idx, &cluster) in labels.iter().enumerate() {
            let row = row_slice(code_slice, row_idx, self.num_subquantizers);
            let cluster_offset = cluster * counts_stride;
            for (subspace, &code) in row.iter().enumerate() {
                let offset = cluster_offset + subspace * self.codebook_size + code as usize;
                counts[offset] += 1;
            }
        }
        if let Some(start) = count_start {
            FitProfile::add_duration(&mut profile.update_counts_seconds, start);
        }

        let vote_start = profile.enabled.then(Instant::now);
        let mut scores = vec![0.0f32; self.codebook_size];
        for subspace in 0..self.num_subquantizers {
            let distance_offset = subspace * self.codebook_size * self.codebook_size;
            for cluster in 0..self.k {
                if cluster_sizes[cluster] == 0 {
                    continue;
                }
                scores.fill(0.0);
                let count_offset = cluster * counts_stride + subspace * self.codebook_size;
                let count_row = &counts[count_offset..count_offset + self.codebook_size];
                for (query_code, &count) in count_row.iter().enumerate() {
                    if count == 0 {
                        continue;
                    }
                    let row_start = distance_offset + query_code * self.codebook_size;
                    let distance_row =
                        &self.codeword_distances[row_start..row_start + self.codebook_size];
                    scaled_add_assign(&mut scores, distance_row, count as f32);
                }

                let (best_code, _) = argmin_slice(&scores);
                centers[[cluster, subspace]] = best_code as u8;
            }
        }
        if let Some(start) = vote_start {
            FitProfile::add_duration(&mut profile.update_vote_seconds, start);
        }

        let empty_clusters: Vec<usize> = cluster_sizes
            .iter()
            .enumerate()
            .filter_map(|(cluster, &size)| (size == 0).then_some(cluster))
            .collect();
        if empty_clusters.is_empty() {
            if let Some(start) = update_start {
                FitProfile::add_duration(&mut profile.update_total_seconds, start);
            }
            return Ok(centers);
        }

        let reseed_start = profile.enabled.then(Instant::now);
        let farthest_points = select_farthest_rows(distances, empty_clusters.len());

        for (cluster, row_idx) in empty_clusters.into_iter().zip(farthest_points.into_iter()) {
            let start = row_idx * self.num_subquantizers;
            let end = start + self.num_subquantizers;
            centers
                .row_mut(cluster)
                .assign(&ArrayView1::from(&code_slice[start..end]));
        }
        if let Some(start) = reseed_start {
            FitProfile::add_duration(&mut profile.update_reseed_seconds, start);
        }
        if let Some(start) = update_start {
            FitProfile::add_duration(&mut profile.update_total_seconds, start);
        }

        Ok(centers)
    }
}

pub(crate) fn compute_codeword_distances(codewords: ArrayView3<'_, f32>) -> Vec<f32> {
    let m = codewords.shape()[0];
    let ks = codewords.shape()[1];
    let ds = codewords.shape()[2];
    let mut output = vec![0f32; m * ks * ks];

    for subspace in 0..m {
        for left in 0..ks {
            for right in 0..ks {
                let mut distance = 0.0;
                for dim in 0..ds {
                    let diff = codewords[[subspace, left, dim]] - codewords[[subspace, right, dim]];
                    distance += diff * diff;
                }
                output[distance_index(subspace, left, right, ks)] = distance;
            }
        }
    }

    output
}

pub(crate) fn distance_index(
    subspace: usize,
    left: usize,
    right: usize,
    codebook_size: usize,
) -> usize {
    (subspace * codebook_size + left) * codebook_size + right
}

fn row_slice<'a>(codes: &'a [u8], row_idx: usize, width: usize) -> &'a [u8] {
    let start = row_idx * width;
    let end = start + width;
    &codes[start..end]
}

fn select_farthest_rows(distances: &[f32], count: usize) -> Vec<usize> {
    if count == 0 {
        return Vec::new();
    }

    let mut heap: BinaryHeap<Reverse<DistanceCandidate>> = BinaryHeap::with_capacity(count);
    for (row_idx, &distance) in distances.iter().enumerate() {
        let candidate = Reverse(DistanceCandidate { distance, row_idx });
        if heap.len() < count {
            heap.push(candidate);
            continue;
        }
        if candidate.0 > heap.peek().expect("heap is non-empty").0 {
            heap.pop();
            heap.push(candidate);
        }
    }

    let mut selected: Vec<DistanceCandidate> =
        heap.into_iter().map(|candidate| candidate.0).collect();
    selected.sort_unstable_by(|left, right| right.cmp(left));
    selected
        .into_iter()
        .map(|candidate| candidate.row_idx)
        .collect()
}

fn assign_with_lookup(
    codes: &[u8],
    lookup_tables: &[f32],
    rows: usize,
    num_subquantizers: usize,
    codebook_size: usize,
    k: usize,
) -> (Vec<usize>, Vec<f32>) {
    let mut labels = vec![0usize; rows];
    let mut distances = vec![0.0f32; rows];
    labels
        .par_iter_mut()
        .zip(distances.par_iter_mut())
        .zip(codes.par_chunks(num_subquantizers).take(rows))
        .for_each(|((label, distance), code_row)| {
            let (best_label, best_distance) =
                select_lookup_min(code_row, lookup_tables, codebook_size, k);
            *label = best_label;
            *distance = best_distance;
        });
    (labels, distances)
}

fn assign_direct(
    codes: &[u8],
    centers: &[u8],
    codeword_distances: &[f32],
    rows: usize,
    num_subquantizers: usize,
    codebook_size: usize,
    k: usize,
) -> (Vec<usize>, Vec<f32>) {
    let mut labels = vec![0usize; rows];
    let mut distances = vec![0.0f32; rows];
    labels
        .par_iter_mut()
        .zip(distances.par_iter_mut())
        .zip(codes.par_chunks(num_subquantizers).take(rows))
        .for_each(|((label, distance), code_row)| {
            let mut best_cluster = 0usize;
            let mut best_distance = f32::INFINITY;

            for cluster in 0..k {
                let center =
                    &centers[cluster * num_subquantizers..(cluster + 1) * num_subquantizers];
                let mut distance = 0.0;
                for subspace in 0..num_subquantizers {
                    distance += codeword_distances[distance_index(
                        subspace,
                        code_row[subspace] as usize,
                        center[subspace] as usize,
                        codebook_size,
                    )];
                }
                if distance < best_distance {
                    best_distance = distance;
                    best_cluster = cluster;
                }
            }

            *label = best_cluster;
            *distance = best_distance;
        });
    (labels, distances)
}

#[cfg(test)]
mod tests {
    use super::select_farthest_rows;

    #[test]
    fn select_farthest_rows_matches_descending_order() {
        let distances = [0.5, 9.0, 4.0, 9.0, 3.5, 8.25];
        assert_eq!(select_farthest_rows(&distances, 0), Vec::<usize>::new());
        assert_eq!(select_farthest_rows(&distances, 1), vec![1]);
        assert_eq!(select_farthest_rows(&distances, 3), vec![1, 3, 5]);
        assert_eq!(select_farthest_rows(&distances, 10), vec![1, 3, 5, 2, 4, 0]);
    }
}
