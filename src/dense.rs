#[cfg(any(feature = "openblas-system", feature = "openblas-static"))]
use ndarray::s;
use ndarray::{Array2, ArrayView1, ArrayView2};
use rand::{Rng, SeedableRng, seq::index::sample};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::error::{Result, invalid_argument};
use crate::pqkmeans::InitMethod;
use crate::simd::{
    add_assign, l2_distance_any as simd_l2_distance,
    nearest_dot_center_any as simd_nearest_dot_center,
    nearest_l2_center_any as simd_nearest_l2_center, simd_runtime_label,
};

const ASSIGN_CHUNK_ROWS: usize = 512;
const DENSE_INIT_MIN_SAMPLE_ROWS: usize = 16_384;
const DENSE_INIT_MAX_SAMPLE_ROWS: usize = 65_536;
const DENSE_INIT_ROWS_PER_CENTER: usize = 256;
#[cfg(any(feature = "openblas-system", feature = "openblas-static"))]
const DENSE_BLAS_MIN_OPS: usize = 1_000_000_000;
#[cfg(any(feature = "openblas-system", feature = "openblas-static"))]
const DENSE_BLAS_MIN_K_L2: usize = 256;
#[cfg(any(feature = "openblas-system", feature = "openblas-static"))]
const DENSE_BLAS_MIN_K_SPHERICAL: usize = 256;
#[cfg(any(feature = "openblas-system", feature = "openblas-static"))]
const DENSE_BLAS_MAX_SCORE_BYTES: usize = 256 << 20;
const UPDATE_CHUNK_ROWS: usize = 4096;
const UPDATE_LARGE_ACCUM_BYTES: usize = 1 << 20;
const UPDATE_SHARDED_MIN_ACCUM_BYTES: usize = 1 << 20;
const UPDATE_SHARDED_MIN_ROWS: usize = 16_384;
const UPDATE_TASKS_PER_THREAD: usize = 2;
const EARLY_STOPPING_MIN_ITERATIONS: usize = 3;
const EARLY_STOPPING_PATIENCE: usize = 2;
const EARLY_STOPPING_RELATIVE_TOLERANCE: f64 = 1.0e-4;
const HAMERLY_MIN_OPS: usize = 32_000_000;
const HAMERLY_AUTO_MAX_K: usize = 24;
const EARLY_ABANDON_MIN_OPS: usize = 64_000_000;

#[derive(Clone, Debug)]
pub struct DenseKMeans {
    k: usize,
    iterations: usize,
    seed: u64,
    verbose: bool,
    init_method: InitMethod,
    early_stopping: bool,
    spherical: bool,
    centers: Option<Array2<f32>>,
    labels: Vec<usize>,
    inertia_history: Vec<f64>,
}

#[derive(Debug, Default)]
struct DenseUpdateScratch {
    sums: Vec<f32>,
    counts: Vec<usize>,
    local_sums: Vec<Vec<f32>>,
    local_counts: Vec<Vec<usize>>,
}

impl DenseUpdateScratch {
    fn new(k: usize, dim: usize) -> Self {
        let mut scratch = Self::default();
        scratch.ensure_global(k, dim);
        scratch
    }

    fn ensure_global(&mut self, k: usize, dim: usize) {
        let accum_len = k.saturating_mul(dim);
        if self.sums.len() != accum_len {
            self.sums.resize(accum_len, 0.0);
        }
        if self.counts.len() != k {
            self.counts.resize(k, 0);
        }
    }

    fn clear_global(&mut self) {
        self.sums.fill(0.0);
        self.counts.fill(0);
    }

    fn ensure_chunk_buffers(&mut self, chunks: usize, k: usize, dim: usize) {
        let accum_len = k.saturating_mul(dim);
        self.ensure_global(k, dim);
        if self.local_sums.len() < chunks {
            self.local_sums
                .resize_with(chunks, || vec![0.0f32; accum_len]);
        }
        if self.local_counts.len() < chunks {
            self.local_counts.resize_with(chunks, || vec![0usize; k]);
        }
        for local in self.local_sums.iter_mut().take(chunks) {
            if local.len() != accum_len {
                local.resize(accum_len, 0.0);
            }
        }
        for local in self.local_counts.iter_mut().take(chunks) {
            if local.len() != k {
                local.resize(k, 0);
            }
        }
    }

    fn reduce_chunk_buffers(&mut self, chunks: usize, k: usize, dim: usize) {
        self.clear_global();
        let accum_len = k.saturating_mul(dim);
        for chunk_idx in 0..chunks {
            let local_sums = &self.local_sums[chunk_idx];
            let local_counts = &self.local_counts[chunk_idx];
            debug_assert_eq!(local_sums.len(), accum_len);
            debug_assert_eq!(local_counts.len(), k);
            for (sum, &value) in self.sums.iter_mut().zip(local_sums.iter()) {
                *sum += value;
            }
            for (count, &value) in self.counts.iter_mut().zip(local_counts.iter()) {
                *count += value;
            }
        }
    }
}

impl DenseKMeans {
    pub fn new(
        k: usize,
        iterations: usize,
        seed: u64,
        verbose: bool,
        init_method: InitMethod,
        early_stopping: bool,
        spherical: bool,
    ) -> Result<Self> {
        if k == 0 {
            return Err(invalid_argument("k must be greater than zero"));
        }
        if iterations == 0 {
            return Err(invalid_argument("iterations must be greater than zero"));
        }
        Ok(Self {
            k,
            iterations,
            seed,
            verbose,
            init_method,
            early_stopping,
            spherical,
            centers: None,
            labels: Vec::new(),
            inertia_history: Vec::new(),
        })
    }

    pub fn fit(&mut self, data: ArrayView2<'_, f32>) -> Result<()> {
        validate_data(data, self.k)?;
        let rows = data.nrows();
        let mut centers = self.initialize_centers(data)?;
        if self.spherical {
            normalize_centers_in_place(&mut centers);
        }

        self.labels.resize(rows, 0);
        let mut distances = vec![0.0f32; rows];
        let row_norms =
            should_precompute_dense_row_norms(rows, self.k, data.ncols(), self.spherical)
                .then(|| squared_row_norms(data));
        let use_hamerly = dense_hamerly_enabled(rows, self.k, data.ncols(), self.spherical)
            && data.is_standard_layout()
            && centers.is_standard_layout();
        let use_early_abandon = !use_hamerly
            && dense_early_abandon_enabled(rows, self.k, data.ncols(), self.spherical)
            && data.is_standard_layout()
            && centers.is_standard_layout();
        let mut upper_bounds = use_hamerly.then(|| vec![f32::INFINITY; rows]);
        let mut lower_bounds = use_hamerly.then(|| vec![0.0f32; rows]);
        let mut center_half_distances = if use_hamerly {
            center_half_min_distances(centers.view())
        } else {
            Vec::new()
        };
        let mut center_movements = vec![0.0f32; self.k];
        let mut max_center_movement = 0.0f32;
        let mut update_scratch = DenseUpdateScratch::new(self.k, data.ncols());
        self.inertia_history.clear();

        for iteration in 0..self.iterations {
            if use_hamerly && !self.spherical {
                if iteration == 0 {
                    assign_dense_with_second_into(
                        data,
                        centers.view(),
                        &mut self.labels,
                        &mut distances,
                        upper_bounds.as_mut().expect("hamerly upper bounds exist"),
                        lower_bounds.as_mut().expect("hamerly lower bounds exist"),
                    );
                } else {
                    assign_dense_hamerly_into(
                        data,
                        centers.view(),
                        &center_half_distances,
                        &center_movements,
                        max_center_movement,
                        &mut self.labels,
                        &mut distances,
                        upper_bounds.as_mut().expect("hamerly upper bounds exist"),
                        lower_bounds.as_mut().expect("hamerly lower bounds exist"),
                    );
                }
            } else if use_early_abandon && iteration > 0 {
                assign_dense_early_abandon_into(
                    data,
                    centers.view(),
                    &mut self.labels,
                    &mut distances,
                );
            } else {
                assign_dense_into(
                    data,
                    centers.view(),
                    row_norms.as_deref(),
                    self.spherical,
                    &mut self.labels,
                    &mut distances,
                );
            }
            let inertia = distances.iter().copied().map(f64::from).sum::<f64>() / rows as f64;
            self.inertia_history.push(inertia);
            if self.verbose {
                eprintln!("iteration={iteration} dense_inertia={inertia:.6}");
            }
            if self.should_stop_early() {
                break;
            }
            let previous_centers = use_hamerly.then(|| centers.clone());
            update_centers_from_labels(
                data,
                &self.labels,
                &distances,
                centers.view_mut(),
                self.spherical,
                &mut update_scratch,
            );
            if let Some(previous) = previous_centers {
                center_movements = center_movements_between(previous.view(), centers.view());
                max_center_movement = center_movements.iter().copied().fold(0.0f32, f32::max);
                center_half_distances = center_half_min_distances(centers.view());
            }
        }

        assign_dense_into(
            data,
            centers.view(),
            row_norms.as_deref(),
            self.spherical,
            &mut self.labels,
            &mut distances,
        );
        if let Some(last) = self.inertia_history.last_mut() {
            *last = distances.iter().copied().map(f64::from).sum::<f64>() / rows as f64;
        }
        self.centers = Some(centers);
        Ok(())
    }

    pub fn fit_predict(&mut self, data: ArrayView2<'_, f32>) -> Result<&[usize]> {
        self.fit(data)?;
        Ok(&self.labels)
    }

    pub fn predict(&self, data: ArrayView2<'_, f32>) -> Result<Vec<usize>> {
        let centers = self
            .centers
            .as_ref()
            .ok_or_else(|| invalid_argument("cluster centers are not initialized"))?;
        if data.ncols() != centers.ncols() {
            return Err(invalid_argument(format!(
                "expected {} columns, got {}",
                centers.ncols(),
                data.ncols()
            )));
        }
        let mut labels = vec![0usize; data.nrows()];
        let mut distances = vec![0.0f32; data.nrows()];
        let row_norms = should_precompute_dense_row_norms(
            data.nrows(),
            centers.nrows(),
            data.ncols(),
            self.spherical,
        )
        .then(|| squared_row_norms(data));
        assign_dense_into(
            data,
            centers.view(),
            row_norms.as_deref(),
            self.spherical,
            &mut labels,
            &mut distances,
        );
        Ok(labels)
    }

    pub fn set_centers(&mut self, mut centers: Array2<f32>) -> Result<()> {
        if centers.nrows() != self.k {
            return Err(invalid_argument(format!(
                "expected {} centers, got {}",
                self.k,
                centers.nrows()
            )));
        }
        if centers.ncols() == 0 {
            return Err(invalid_argument("centers must have at least one column"));
        }
        if self.spherical {
            normalize_centers_in_place(&mut centers);
        }
        self.centers = Some(centers);
        Ok(())
    }

    pub fn centers(&self) -> Result<ArrayView2<'_, f32>> {
        self.centers
            .as_ref()
            .map(|centers| centers.view())
            .ok_or_else(|| invalid_argument("cluster centers are not initialized"))
    }

    pub fn labels(&self) -> &[usize] {
        &self.labels
    }

    pub fn inertia_history(&self) -> &[f64] {
        &self.inertia_history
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

    pub fn spherical(&self) -> bool {
        self.spherical
    }

    fn initialize_centers(&self, data: ArrayView2<'_, f32>) -> Result<Array2<f32>> {
        let selected = match self.init_method {
            InitMethod::FarthestFirst => initialize_farthest_first_indices(data, self.k, self.seed),
            InitMethod::KMeansPlusPlus => {
                initialize_kmeans_plus_plus_indices(data, self.k, self.seed)
            }
            InitMethod::Random => initialize_random_indices(data.nrows(), self.k, self.seed),
        }?;
        let mut centers = Array2::<f32>::zeros((self.k, data.ncols()));
        for (center_idx, row_idx) in selected.into_iter().enumerate() {
            centers.row_mut(center_idx).assign(&data.row(row_idx));
        }
        Ok(centers)
    }

    fn should_stop_early(&self) -> bool {
        if !self.early_stopping || self.inertia_history.len() < EARLY_STOPPING_MIN_ITERATIONS + 1 {
            return false;
        }
        let history = &self.inertia_history;
        let last = history[history.len() - 1];
        let previous = history[history.len() - 2];
        if previous <= f64::EPSILON {
            return false;
        }
        let relative = (previous - last).abs() / previous.abs().max(f64::EPSILON);
        if relative > EARLY_STOPPING_RELATIVE_TOLERANCE {
            return false;
        }
        history
            .windows(2)
            .rev()
            .take(EARLY_STOPPING_PATIENCE)
            .all(|window| {
                let before = window[0].abs().max(f64::EPSILON);
                (window[0] - window[1]).abs() / before <= EARLY_STOPPING_RELATIVE_TOLERANCE
            })
    }
}

fn validate_data(data: ArrayView2<'_, f32>, k: usize) -> Result<()> {
    if data.nrows() == 0 {
        return Err(invalid_argument("data must have at least one row"));
    }
    if data.ncols() == 0 {
        return Err(invalid_argument("data must have at least one column"));
    }
    if k > data.nrows() {
        return Err(invalid_argument(format!(
            "k ({k}) cannot exceed number of rows ({})",
            data.nrows()
        )));
    }
    Ok(())
}

fn initialize_random_indices(rows: usize, k: usize, seed: u64) -> Result<Vec<usize>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    Ok(sample(&mut rng, rows, k).into_vec())
}

fn initialize_farthest_first_indices(
    data: ArrayView2<'_, f32>,
    k: usize,
    seed: u64,
) -> Result<Vec<usize>> {
    let candidate_rows = initialization_candidate_rows(data.nrows(), k, seed);
    let first = candidate_rows[0];
    let mut selected = vec![first];
    let mut min_distances = vec![f32::INFINITY; candidate_rows.len()];
    update_min_l2_distances(data, data.row(first), &candidate_rows, &mut min_distances);
    min_distances[0] = -1.0;

    for _ in 1..k {
        let next_pos = farthest_index(&min_distances)
            .ok_or_else(|| invalid_argument("failed to choose an initial cluster center"))?;
        let next = candidate_rows[next_pos];
        selected.push(next);
        update_min_l2_distances(data, data.row(next), &candidate_rows, &mut min_distances);
        min_distances[next_pos] = -1.0;
    }
    Ok(selected)
}

fn initialize_kmeans_plus_plus_indices(
    data: ArrayView2<'_, f32>,
    k: usize,
    seed: u64,
) -> Result<Vec<usize>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let candidate_rows = initialization_candidate_rows(data.nrows(), k, seed);
    let first = candidate_rows[0];
    let mut selected = vec![first];
    let mut min_distances = vec![f32::INFINITY; candidate_rows.len()];
    update_min_l2_distances(data, data.row(first), &candidate_rows, &mut min_distances);
    min_distances[0] = -1.0;

    for _ in 1..k {
        let next_pos = choose_weighted_distance_index(&mut rng, &min_distances)
            .or_else(|| farthest_index(&min_distances))
            .ok_or_else(|| invalid_argument("failed to choose an initial cluster center"))?;
        let next = candidate_rows[next_pos];
        selected.push(next);
        update_min_l2_distances(data, data.row(next), &candidate_rows, &mut min_distances);
        min_distances[next_pos] = -1.0;
    }
    Ok(selected)
}

fn initialization_candidate_rows(rows: usize, k: usize, seed: u64) -> Vec<usize> {
    let target = initialization_sample_target(rows, k);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    sample(&mut rng, rows, target).into_vec()
}

fn initialization_sample_target(rows: usize, k: usize) -> usize {
    if rows == 0 {
        return 0;
    }
    if let Some(value) = env_usize("CLOSTERA_DENSE_INIT_SAMPLE_ROWS").filter(|&value| value > 0) {
        return rows.min(value.max(k));
    }
    let min_rows = env_usize("CLOSTERA_DENSE_INIT_MIN_SAMPLE_ROWS")
        .filter(|&value| value > 0)
        .unwrap_or(DENSE_INIT_MIN_SAMPLE_ROWS);
    let max_rows = env_usize("CLOSTERA_DENSE_INIT_MAX_SAMPLE_ROWS")
        .filter(|&value| value > 0)
        .unwrap_or(DENSE_INIT_MAX_SAMPLE_ROWS)
        .max(min_rows);
    let rows_per_center = env_usize("CLOSTERA_DENSE_INIT_ROWS_PER_CENTER")
        .filter(|&value| value > 0)
        .unwrap_or(DENSE_INIT_ROWS_PER_CENTER);
    let adaptive_rows = k.saturating_mul(rows_per_center);
    let target = adaptive_rows.max(min_rows).min(max_rows).max(k);
    rows.min(target)
}

fn update_min_l2_distances(
    data: ArrayView2<'_, f32>,
    center: ArrayView1<'_, f32>,
    candidate_rows: &[usize],
    min_distances: &mut [f32],
) {
    debug_assert_eq!(candidate_rows.len(), min_distances.len());
    min_distances
        .par_chunks_mut(ASSIGN_CHUNK_ROWS)
        .enumerate()
        .for_each(|(chunk_idx, distances)| {
            let start = chunk_idx * ASSIGN_CHUNK_ROWS;
            for (local_row, distance) in distances.iter_mut().enumerate() {
                let row_idx = candidate_rows[start + local_row];
                let candidate = l2_distance(data.row(row_idx), center);
                if candidate < *distance {
                    *distance = candidate;
                }
            }
        });
}

fn farthest_index(distances: &[f32]) -> Option<usize> {
    distances
        .iter()
        .enumerate()
        .filter(|(_, distance)| distance.is_finite() && **distance >= 0.0)
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(row_idx, _)| row_idx)
}

fn choose_weighted_distance_index(rng: &mut ChaCha8Rng, distances: &[f32]) -> Option<usize> {
    let total = distances
        .iter()
        .filter(|&&distance| distance.is_finite() && distance > 0.0)
        .map(|&distance| distance as f64)
        .sum::<f64>();
    if total <= f64::EPSILON {
        return None;
    }
    let mut target = rng.random_range(0.0..total);
    for (row_idx, &distance) in distances.iter().enumerate() {
        if !distance.is_finite() || distance <= 0.0 {
            continue;
        }
        target -= distance as f64;
        if target <= 0.0 {
            return Some(row_idx);
        }
    }
    farthest_index(distances)
}

fn assign_dense_into(
    data: ArrayView2<'_, f32>,
    centers: ArrayView2<'_, f32>,
    row_norms: Option<&[f32]>,
    spherical: bool,
    labels: &mut [usize],
    distances: &mut [f32],
) {
    debug_assert_eq!(labels.len(), data.nrows());
    debug_assert_eq!(distances.len(), data.nrows());
    let blas_candidate = dense_blas_may_run(data.nrows(), centers.nrows(), data.ncols(), spherical);
    let center_norms = (!spherical && blas_candidate).then(|| center_squared_norms(centers));
    if blas_candidate
        && assign_dense_blas_into(
            data,
            centers,
            row_norms,
            center_norms.as_deref(),
            spherical,
            labels,
            distances,
        )
    {
        return;
    }
    if data.is_standard_layout() && centers.is_standard_layout() {
        if let (Some(data_slice), Some(center_slice)) = (data.as_slice(), centers.as_slice()) {
            assign_dense_slices_into(
                data_slice,
                center_slice,
                data.nrows(),
                centers.nrows(),
                data.ncols(),
                spherical,
                labels,
                distances,
            );
            return;
        }
    }
    labels
        .par_chunks_mut(ASSIGN_CHUNK_ROWS)
        .zip(distances.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .enumerate()
        .for_each(|(chunk_idx, (label_chunk, distance_chunk))| {
            let start = chunk_idx * ASSIGN_CHUNK_ROWS;
            for local_row in 0..label_chunk.len() {
                let row = data.row(start + local_row);
                let (label, distance) = if spherical {
                    nearest_cosine_center(row, centers)
                } else {
                    nearest_l2_center(row, centers)
                };
                label_chunk[local_row] = label;
                distance_chunk[local_row] = distance;
            }
        });
}

#[cfg(any(feature = "openblas-system", feature = "openblas-static"))]
fn dense_blas_forced() -> bool {
    matches!(
        std::env::var("CLOSTERA_DENSE_ASSIGN")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .replace('-', "")
            .replace('_', "")
            .as_str(),
        "blas" | "sgemm" | "gemm"
    )
}

#[cfg(any(feature = "openblas-system", feature = "openblas-static"))]
fn dense_blas_enabled() -> bool {
    match std::env::var("CLOSTERA_DENSE_ASSIGN") {
        Ok(value) => !matches!(
            value.to_ascii_lowercase().as_str(),
            "scalar" | "row" | "rows" | "manual"
        ),
        Err(_) => true,
    }
}

fn should_precompute_dense_row_norms(rows: usize, k: usize, dim: usize, spherical: bool) -> bool {
    !spherical && dense_blas_may_run(rows, k, dim, spherical)
}

#[cfg(any(feature = "openblas-system", feature = "openblas-static"))]
fn dense_blas_may_run(rows: usize, k: usize, dim: usize, spherical: bool) -> bool {
    if !dense_blas_enabled() {
        return false;
    }
    if rows == 0 || k == 0 || dim == 0 {
        return false;
    }
    if dense_blas_forced() {
        return true;
    }
    let min_k = dense_blas_min_k(spherical);
    if k < min_k {
        return false;
    }
    let min_ops = env_usize("CLOSTERA_DENSE_BLAS_MIN_OPS").unwrap_or(DENSE_BLAS_MIN_OPS);
    rows.saturating_mul(k).saturating_mul(dim) >= min_ops
}

#[cfg(not(any(feature = "openblas-system", feature = "openblas-static")))]
fn dense_blas_may_run(_rows: usize, _k: usize, _dim: usize, _spherical: bool) -> bool {
    false
}

#[cfg(any(feature = "openblas-system", feature = "openblas-static"))]
fn dense_blas_min_k(spherical: bool) -> usize {
    if let Some(value) = env_usize("CLOSTERA_DENSE_BLAS_MIN_K") {
        return value;
    }
    if spherical {
        env_usize("CLOSTERA_DENSE_BLAS_MIN_K_COSINE").unwrap_or(DENSE_BLAS_MIN_K_SPHERICAL)
    } else {
        env_usize("CLOSTERA_DENSE_BLAS_MIN_K_L2").unwrap_or(DENSE_BLAS_MIN_K_L2)
    }
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
}

fn dense_hamerly_enabled(rows: usize, k: usize, dim: usize, spherical: bool) -> bool {
    if spherical || rows == 0 || k < 8 || dim == 0 {
        return false;
    }
    let env = std::env::var("CLOSTERA_DENSE_HAMERLY")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .replace('-', "")
        .replace('_', "");
    let forced = matches!(
        env.as_str(),
        "1" | "true" | "yes" | "on" | "enable" | "enabled"
    );
    let auto = matches!(env.as_str(), "auto" | "adaptive");
    let disabled = matches!(
        env.as_str(),
        "" | "0" | "false" | "no" | "off" | "disable" | "disabled"
    );
    if disabled {
        return false;
    }
    if !forced && !auto {
        return false;
    }
    if auto && k > HAMERLY_AUTO_MAX_K {
        return false;
    };
    rows.saturating_mul(k).saturating_mul(dim) >= HAMERLY_MIN_OPS
}

fn dense_early_abandon_enabled(rows: usize, k: usize, dim: usize, spherical: bool) -> bool {
    if spherical || rows == 0 || k < 8 || dim < 64 {
        return false;
    }
    let env = std::env::var("CLOSTERA_DENSE_EARLY_ABANDON")
        .or_else(|_| std::env::var("CLOSTERA_DENSE_ASSIGN_BOUND"))
        .unwrap_or_default()
        .to_ascii_lowercase()
        .replace('-', "")
        .replace('_', "");
    let forced = matches!(
        env.as_str(),
        "1" | "true" | "yes" | "on" | "enable" | "enabled" | "bound" | "bounded"
    );
    let auto = matches!(env.as_str(), "auto" | "adaptive");
    if !forced && !auto {
        return false;
    }
    if auto && simd_runtime_label() != "scalar" {
        return false;
    }
    if auto && rows.saturating_mul(k).saturating_mul(dim) < EARLY_ABANDON_MIN_OPS {
        return false;
    }
    true
}

#[cfg(any(feature = "openblas-system", feature = "openblas-static"))]
fn assign_dense_blas_into(
    data: ArrayView2<'_, f32>,
    centers: ArrayView2<'_, f32>,
    row_norms: Option<&[f32]>,
    center_norms: Option<&[f32]>,
    spherical: bool,
    labels: &mut [usize],
    distances: &mut [f32],
) -> bool {
    if !data.is_standard_layout() || !centers.is_standard_layout() {
        return false;
    }
    let rows = data.nrows();
    let k = centers.nrows();
    let dim = data.ncols();
    if rows == 0 || k == 0 || dim == 0 || centers.ncols() != dim {
        return false;
    }
    if !dense_blas_enabled() {
        return false;
    }
    let max_block_rows = (DENSE_BLAS_MAX_SCORE_BYTES / (k * std::mem::size_of::<f32>())).max(1);
    let block_rows = rows.min(max_block_rows).max(1024);
    let center_norms = if spherical { None } else { center_norms };
    if !spherical && (center_norms.is_none() || row_norms.is_none()) {
        return false;
    }

    for start in (0..rows).step_by(block_rows) {
        let end = (start + block_rows).min(rows);
        let block = data.slice(s![start..end, ..]);
        let scores = block.dot(&centers.t());
        if spherical {
            assign_cosine_scores(start, scores.view(), labels, distances);
        } else {
            assign_l2_scores(
                start,
                scores.view(),
                row_norms,
                center_norms.expect("center norms are present for L2 assignment"),
                labels,
                distances,
            );
        }
    }
    true
}

#[cfg(not(any(feature = "openblas-system", feature = "openblas-static")))]
fn assign_dense_blas_into(
    _data: ArrayView2<'_, f32>,
    _centers: ArrayView2<'_, f32>,
    _row_norms: Option<&[f32]>,
    _center_norms: Option<&[f32]>,
    _spherical: bool,
    _labels: &mut [usize],
    _distances: &mut [f32],
) -> bool {
    false
}

#[cfg(any(feature = "openblas-system", feature = "openblas-static"))]
fn assign_cosine_scores(
    row_offset: usize,
    scores: ArrayView2<'_, f32>,
    labels: &mut [usize],
    distances: &mut [f32],
) {
    for (local_row, score_row) in scores.outer_iter().enumerate() {
        let mut best_label = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (center_idx, &score) in score_row.iter().enumerate() {
            if score > best_score {
                best_score = score;
                best_label = center_idx;
            }
        }
        let row_idx = row_offset + local_row;
        labels[row_idx] = best_label;
        distances[row_idx] = 1.0 - best_score;
    }
}

#[cfg(any(feature = "openblas-system", feature = "openblas-static"))]
fn assign_l2_scores(
    row_offset: usize,
    scores: ArrayView2<'_, f32>,
    row_norms: Option<&[f32]>,
    center_norms: &[f32],
    labels: &mut [usize],
    distances: &mut [f32],
) {
    for (local_row, score_row) in scores.outer_iter().enumerate() {
        let row_idx = row_offset + local_row;
        let row_norm = row_norms
            .map(|norms| norms[row_idx])
            .expect("row norms are present for BLAS L2 assignment");
        let mut best_label = 0usize;
        let mut best_distance = f32::INFINITY;
        for (center_idx, &score) in score_row.iter().enumerate() {
            let distance = (row_norm + center_norms[center_idx] - 2.0 * score).max(0.0);
            if distance < best_distance {
                best_distance = distance;
                best_label = center_idx;
            }
        }
        labels[row_idx] = best_label;
        distances[row_idx] = best_distance;
    }
}

fn assign_dense_slices_into(
    data: &[f32],
    centers: &[f32],
    rows: usize,
    k: usize,
    dim: usize,
    spherical: bool,
    labels: &mut [usize],
    distances: &mut [f32],
) {
    debug_assert_eq!(data.len(), rows * dim);
    debug_assert_eq!(centers.len(), k * dim);
    if assign_dense_transposed_avx512_into(
        data, centers, rows, k, dim, spherical, labels, distances,
    ) {
        return;
    }
    labels
        .par_chunks_mut(ASSIGN_CHUNK_ROWS)
        .zip(distances.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .enumerate()
        .for_each(|(chunk_idx, (label_chunk, distance_chunk))| {
            let start = chunk_idx * ASSIGN_CHUNK_ROWS;
            for local_row in 0..label_chunk.len() {
                let row_idx = start + local_row;
                let row = &data[row_idx * dim..(row_idx + 1) * dim];
                let (label, distance) = if spherical {
                    nearest_cosine_center_slice(row, centers, k, dim)
                } else {
                    nearest_l2_center_slice(row, centers, k, dim)
                };
                label_chunk[local_row] = label;
                distance_chunk[local_row] = distance;
            }
        });
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn assign_dense_transposed_avx512_into(
    data: &[f32],
    centers: &[f32],
    rows: usize,
    k: usize,
    dim: usize,
    spherical: bool,
    labels: &mut [usize],
    distances: &mut [f32],
) -> bool {
    debug_assert_eq!(data.len(), rows * dim);
    debug_assert_eq!(labels.len(), rows);
    debug_assert_eq!(distances.len(), rows);
    if simd_runtime_label() != "avx512" || k < 16 || k > 64 || dim < 64 {
        return false;
    }
    let mode = std::env::var("CLOSTERA_DENSE_TRANSPOSED")
        .unwrap_or_else(|_| "auto".to_owned())
        .to_ascii_lowercase()
        .replace('-', "")
        .replace('_', "");
    if matches!(
        mode.as_str(),
        "0" | "false" | "no" | "off" | "disable" | "disabled"
    ) {
        return false;
    }
    let padded_k = k.div_ceil(16) * 16;
    let mut transposed = vec![0.0f32; dim * padded_k];
    for center_idx in 0..k {
        let center_offset = center_idx * dim;
        for feature in 0..dim {
            transposed[feature * padded_k + center_idx] = centers[center_offset + feature];
        }
    }
    labels
        .par_chunks_mut(ASSIGN_CHUNK_ROWS)
        .zip(distances.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .enumerate()
        .for_each(|(chunk_idx, (label_chunk, distance_chunk))| {
            let start = chunk_idx * ASSIGN_CHUNK_ROWS;
            for local_row in 0..label_chunk.len() {
                let row_idx = start + local_row;
                let row = &data[row_idx * dim..(row_idx + 1) * dim];
                let (label, distance) = unsafe {
                    if spherical {
                        let (label, score) = nearest_dot_center_transposed_avx512(
                            row,
                            &transposed,
                            k,
                            padded_k,
                            dim,
                        );
                        (label, 1.0 - score)
                    } else {
                        nearest_l2_center_transposed_avx512(row, &transposed, k, padded_k, dim)
                    }
                };
                label_chunk[local_row] = label;
                distance_chunk[local_row] = distance;
            }
        });
    true
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn assign_dense_transposed_avx512_into(
    _data: &[f32],
    _centers: &[f32],
    _rows: usize,
    _k: usize,
    _dim: usize,
    _spherical: bool,
    _labels: &mut [usize],
    _distances: &mut [f32],
) -> bool {
    false
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn nearest_l2_center_transposed_avx512(
    row: &[f32],
    transposed: &[f32],
    k: usize,
    padded_k: usize,
    dim: usize,
) -> (usize, f32) {
    use std::arch::x86_64::*;

    let chunks = padded_k / 16;
    debug_assert!((1..=4).contains(&chunks));
    let mut acc = [_mm512_setzero_ps(); 4];
    for feature in 0..dim {
        let value = _mm512_set1_ps(unsafe { *row.get_unchecked(feature) });
        let base = unsafe { transposed.as_ptr().add(feature * padded_k) };
        for (chunk_idx, slot) in acc.iter_mut().enumerate().take(chunks) {
            let center_values = unsafe { _mm512_loadu_ps(base.add(chunk_idx * 16)) };
            let diff = _mm512_sub_ps(value, center_values);
            *slot = _mm512_add_ps(*slot, _mm512_mul_ps(diff, diff));
        }
    }
    let mut best_label = 0usize;
    let mut best_distance = f32::INFINITY;
    let mut lanes = [0.0f32; 16];
    for (chunk_idx, values) in acc.iter().enumerate().take(chunks) {
        unsafe { _mm512_storeu_ps(lanes.as_mut_ptr(), *values) };
        let base_label = chunk_idx * 16;
        let valid = (k - base_label).min(16);
        for (lane, &distance) in lanes.iter().enumerate().take(valid) {
            if distance < best_distance {
                best_distance = distance;
                best_label = base_label + lane;
            }
        }
    }
    (best_label, best_distance)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn nearest_dot_center_transposed_avx512(
    row: &[f32],
    transposed: &[f32],
    k: usize,
    padded_k: usize,
    dim: usize,
) -> (usize, f32) {
    use std::arch::x86_64::*;

    let chunks = padded_k / 16;
    debug_assert!((1..=4).contains(&chunks));
    let mut acc = [_mm512_setzero_ps(); 4];
    for feature in 0..dim {
        let value = _mm512_set1_ps(unsafe { *row.get_unchecked(feature) });
        let base = unsafe { transposed.as_ptr().add(feature * padded_k) };
        for (chunk_idx, slot) in acc.iter_mut().enumerate().take(chunks) {
            let center_values = unsafe { _mm512_loadu_ps(base.add(chunk_idx * 16)) };
            *slot = _mm512_add_ps(*slot, _mm512_mul_ps(value, center_values));
        }
    }
    let mut best_label = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    let mut lanes = [0.0f32; 16];
    for (chunk_idx, values) in acc.iter().enumerate().take(chunks) {
        unsafe { _mm512_storeu_ps(lanes.as_mut_ptr(), *values) };
        let base_label = chunk_idx * 16;
        let valid = (k - base_label).min(16);
        for (lane, &score) in lanes.iter().enumerate().take(valid) {
            if score > best_score {
                best_score = score;
                best_label = base_label + lane;
            }
        }
    }
    (best_label, best_score)
}

fn assign_dense_with_second_into(
    data: ArrayView2<'_, f32>,
    centers: ArrayView2<'_, f32>,
    labels: &mut [usize],
    distances: &mut [f32],
    upper_bounds: &mut [f32],
    lower_bounds: &mut [f32],
) {
    debug_assert!(data.is_standard_layout());
    debug_assert!(centers.is_standard_layout());
    let data_slice = data.as_slice().expect("standard-layout data is contiguous");
    let center_slice = centers
        .as_slice()
        .expect("standard-layout centers are contiguous");
    let rows = data.nrows();
    let k = centers.nrows();
    let dim = data.ncols();
    debug_assert_eq!(labels.len(), rows);
    debug_assert_eq!(distances.len(), rows);
    labels
        .par_chunks_mut(ASSIGN_CHUNK_ROWS)
        .zip(distances.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .zip(upper_bounds.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .zip(lower_bounds.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .enumerate()
        .for_each(
            |(chunk_idx, (((label_chunk, distance_chunk), upper_chunk), lower_chunk))| {
                let start = chunk_idx * ASSIGN_CHUNK_ROWS;
                for local_row in 0..label_chunk.len() {
                    let row_idx = start + local_row;
                    let row = &data_slice[row_idx * dim..(row_idx + 1) * dim];
                    let (label, best_distance, second_distance) =
                        nearest_two_l2_center_slice(row, center_slice, k, dim);
                    label_chunk[local_row] = label;
                    distance_chunk[local_row] = best_distance;
                    upper_chunk[local_row] = best_distance.sqrt();
                    lower_chunk[local_row] = second_distance.sqrt();
                }
            },
        );
}

fn assign_dense_early_abandon_into(
    data: ArrayView2<'_, f32>,
    centers: ArrayView2<'_, f32>,
    labels: &mut [usize],
    distances: &mut [f32],
) {
    debug_assert!(data.is_standard_layout());
    debug_assert!(centers.is_standard_layout());
    let data_slice = data.as_slice().expect("standard-layout data is contiguous");
    let center_slice = centers
        .as_slice()
        .expect("standard-layout centers are contiguous");
    let rows = data.nrows();
    let k = centers.nrows();
    let dim = data.ncols();
    debug_assert_eq!(labels.len(), rows);
    debug_assert_eq!(distances.len(), rows);
    labels
        .par_chunks_mut(ASSIGN_CHUNK_ROWS)
        .zip(distances.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .enumerate()
        .for_each(|(chunk_idx, (label_chunk, distance_chunk))| {
            let start = chunk_idx * ASSIGN_CHUNK_ROWS;
            for local_row in 0..label_chunk.len() {
                let row_idx = start + local_row;
                let row = &data_slice[row_idx * dim..(row_idx + 1) * dim];
                let previous_label = label_chunk[local_row].min(k - 1);
                let previous_center =
                    &center_slice[previous_label * dim..(previous_label + 1) * dim];
                let mut best_label = previous_label;
                let mut best_distance = l2_distance_slice(row, previous_center);

                for center_idx in 0..k {
                    if center_idx == previous_label {
                        continue;
                    }
                    let center = &center_slice[center_idx * dim..(center_idx + 1) * dim];
                    let distance = l2_distance_bounded_slice(row, center, best_distance);
                    if distance < best_distance {
                        best_distance = distance;
                        best_label = center_idx;
                    } else if center_idx < best_label && distance == best_distance {
                        let exact_distance = l2_distance_slice(row, center);
                        if exact_distance <= best_distance {
                            best_distance = exact_distance;
                            best_label = center_idx;
                        }
                    }
                }
                label_chunk[local_row] = best_label;
                distance_chunk[local_row] = best_distance;
            }
        });
}

fn assign_dense_hamerly_into(
    data: ArrayView2<'_, f32>,
    centers: ArrayView2<'_, f32>,
    center_half_distances: &[f32],
    center_movements: &[f32],
    max_center_movement: f32,
    labels: &mut [usize],
    distances: &mut [f32],
    upper_bounds: &mut [f32],
    lower_bounds: &mut [f32],
) {
    debug_assert!(data.is_standard_layout());
    debug_assert!(centers.is_standard_layout());
    let data_slice = data.as_slice().expect("standard-layout data is contiguous");
    let center_slice = centers
        .as_slice()
        .expect("standard-layout centers are contiguous");
    let rows = data.nrows();
    let k = centers.nrows();
    let dim = data.ncols();
    debug_assert_eq!(labels.len(), rows);
    debug_assert_eq!(distances.len(), rows);
    labels
        .par_chunks_mut(ASSIGN_CHUNK_ROWS)
        .zip(distances.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .zip(upper_bounds.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .zip(lower_bounds.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .enumerate()
        .for_each(
            |(chunk_idx, (((label_chunk, distance_chunk), upper_chunk), lower_chunk))| {
                let start = chunk_idx * ASSIGN_CHUNK_ROWS;
                for local_row in 0..label_chunk.len() {
                    let row_idx = start + local_row;
                    let row = &data_slice[row_idx * dim..(row_idx + 1) * dim];
                    let current_label = label_chunk[local_row];
                    let updated_upper_bound =
                        upper_chunk[local_row] + center_movements[current_label];
                    let adjusted_lower = (lower_chunk[local_row] - max_center_movement).max(0.0);
                    let bound = adjusted_lower.max(center_half_distances[current_label]);

                    if updated_upper_bound <= bound {
                        let center = &center_slice[current_label * dim..(current_label + 1) * dim];
                        let assigned_distance = l2_distance_slice(row, center);
                        distance_chunk[local_row] = assigned_distance;
                        upper_chunk[local_row] = assigned_distance.sqrt();
                        lower_chunk[local_row] = adjusted_lower;
                        continue;
                    }

                    let center = &center_slice[current_label * dim..(current_label + 1) * dim];
                    let assigned_distance = l2_distance_slice(row, center);
                    let assigned_upper = assigned_distance.sqrt();
                    if assigned_upper <= bound {
                        distance_chunk[local_row] = assigned_distance;
                        upper_chunk[local_row] = assigned_upper;
                        lower_chunk[local_row] = adjusted_lower;
                        continue;
                    }

                    let (label, best_distance, second_distance) =
                        nearest_two_l2_center_slice(row, center_slice, k, dim);
                    label_chunk[local_row] = label;
                    distance_chunk[local_row] = best_distance;
                    upper_chunk[local_row] = best_distance.sqrt();
                    lower_chunk[local_row] = second_distance.sqrt();
                }
            },
        );
}

fn nearest_l2_center(row: ArrayView1<'_, f32>, centers: ArrayView2<'_, f32>) -> (usize, f32) {
    let mut best_label = 0usize;
    let mut best_distance = f32::INFINITY;
    for (center_idx, center) in centers.outer_iter().enumerate() {
        let distance = l2_distance(row, center);
        if distance < best_distance {
            best_distance = distance;
            best_label = center_idx;
        }
    }
    (best_label, best_distance)
}

fn nearest_cosine_center(row: ArrayView1<'_, f32>, centers: ArrayView2<'_, f32>) -> (usize, f32) {
    let mut best_label = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for (center_idx, center) in centers.outer_iter().enumerate() {
        let score = dot(row, center);
        if score > best_score {
            best_score = score;
            best_label = center_idx;
        }
    }
    (best_label, 1.0 - best_score)
}

fn l2_distance(left: ArrayView1<'_, f32>, right: ArrayView1<'_, f32>) -> f32 {
    if let (Some(left), Some(right)) = (left.as_slice(), right.as_slice()) {
        return l2_distance_slice(left, right);
    }
    left.iter()
        .zip(right.iter())
        .map(|(&l, &r)| square(l - r))
        .sum()
}

fn dot(left: ArrayView1<'_, f32>, right: ArrayView1<'_, f32>) -> f32 {
    if let (Some(left), Some(right)) = (left.as_slice(), right.as_slice()) {
        return dot_slice(left, right);
    }
    left.iter().zip(right.iter()).map(|(&l, &r)| l * r).sum()
}

#[inline(always)]
fn nearest_l2_center_slice(row: &[f32], centers: &[f32], k: usize, dim: usize) -> (usize, f32) {
    simd_nearest_l2_center(row, centers, k, dim)
}

#[inline(always)]
fn nearest_two_l2_center_slice(
    row: &[f32],
    centers: &[f32],
    k: usize,
    dim: usize,
) -> (usize, f32, f32) {
    let mut best_label = 0usize;
    let mut best_distance = f32::INFINITY;
    let mut second_distance = f32::INFINITY;
    for center_idx in 0..k {
        let offset = center_idx * dim;
        let distance = l2_distance_slice(row, &centers[offset..offset + dim]);
        if distance < best_distance {
            second_distance = best_distance;
            best_distance = distance;
            best_label = center_idx;
        } else if distance < second_distance {
            second_distance = distance;
        }
    }
    (best_label, best_distance, second_distance)
}

#[inline(always)]
fn nearest_cosine_center_slice(row: &[f32], centers: &[f32], k: usize, dim: usize) -> (usize, f32) {
    let (best_label, best_score) = simd_nearest_dot_center(row, centers, k, dim);
    (best_label, 1.0 - best_score)
}

#[inline(always)]
fn l2_distance_slice(left: &[f32], right: &[f32]) -> f32 {
    simd_l2_distance(left, right)
}

#[inline(always)]
fn l2_distance_bounded_slice(left: &[f32], right: &[f32], cutoff: f32) -> f32 {
    debug_assert_eq!(left.len(), right.len());
    if !cutoff.is_finite() {
        return l2_distance_slice(left, right);
    }
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let mut idx = 0usize;
    let len = left.len();
    while idx + 16 <= len {
        for lane in 0..4 {
            let diff = left[idx + lane] - right[idx + lane];
            sum0 += diff * diff;
        }
        for lane in 4..8 {
            let diff = left[idx + lane] - right[idx + lane];
            sum1 += diff * diff;
        }
        for lane in 8..12 {
            let diff = left[idx + lane] - right[idx + lane];
            sum2 += diff * diff;
        }
        for lane in 12..16 {
            let diff = left[idx + lane] - right[idx + lane];
            sum3 += diff * diff;
        }
        idx += 16;
        if sum0 + sum1 + sum2 + sum3 >= cutoff {
            return cutoff;
        }
    }
    let mut total = sum0 + sum1 + sum2 + sum3;
    while idx < len {
        let diff = left[idx] - right[idx];
        total += diff * diff;
        if total >= cutoff {
            return cutoff;
        }
        idx += 1;
    }
    total
}

#[inline(always)]
fn dot_slice(left: &[f32], right: &[f32]) -> f32 {
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let mut chunks = left.chunks_exact(4);
    let mut right_chunks = right.chunks_exact(4);
    for (left_chunk, right_chunk) in chunks.by_ref().zip(right_chunks.by_ref()) {
        sum0 += left_chunk[0] * right_chunk[0];
        sum1 += left_chunk[1] * right_chunk[1];
        sum2 += left_chunk[2] * right_chunk[2];
        sum3 += left_chunk[3] * right_chunk[3];
    }
    let tail = chunks
        .remainder()
        .iter()
        .zip(right_chunks.remainder().iter())
        .map(|(&l, &r)| l * r)
        .sum::<f32>();
    sum0 + sum1 + sum2 + sum3 + tail
}

#[inline(always)]
fn square(value: f32) -> f32 {
    value * value
}

fn squared_norm(row: ArrayView1<'_, f32>) -> f32 {
    if let Some(row) = row.as_slice() {
        return squared_norm_slice(row);
    }
    row.iter().map(|value| value * value).sum()
}

#[inline(always)]
fn squared_norm_slice(row: &[f32]) -> f32 {
    dot_slice(row, row)
}

fn squared_row_norms(data: ArrayView2<'_, f32>) -> Vec<f32> {
    if data.is_standard_layout() {
        if let Some(slice) = data.as_slice() {
            let dim = data.ncols();
            return slice.par_chunks(dim).map(squared_norm_slice).collect();
        }
    }
    data.outer_iter()
        .into_par_iter()
        .map(squared_norm)
        .collect()
}

fn center_squared_norms(centers: ArrayView2<'_, f32>) -> Vec<f32> {
    if centers.is_standard_layout() {
        if let Some(slice) = centers.as_slice() {
            let dim = centers.ncols();
            return slice.par_chunks(dim).map(squared_norm_slice).collect();
        }
    }
    centers
        .outer_iter()
        .into_par_iter()
        .map(squared_norm)
        .collect()
}

fn center_movements_between(
    previous: ArrayView2<'_, f32>,
    current: ArrayView2<'_, f32>,
) -> Vec<f32> {
    debug_assert_eq!(previous.dim(), current.dim());
    if previous.is_standard_layout() && current.is_standard_layout() {
        if let (Some(previous_slice), Some(current_slice)) =
            (previous.as_slice(), current.as_slice())
        {
            let dim = previous.ncols();
            return previous_slice
                .par_chunks(dim)
                .zip(current_slice.par_chunks(dim))
                .map(|(left, right)| l2_distance_slice(left, right).sqrt())
                .collect();
        }
    }
    previous
        .outer_iter()
        .into_par_iter()
        .zip(current.outer_iter().into_par_iter())
        .map(|(left, right)| l2_distance(left, right).sqrt())
        .collect()
}

fn center_half_min_distances(centers: ArrayView2<'_, f32>) -> Vec<f32> {
    let k = centers.nrows();
    if k <= 1 {
        return vec![f32::INFINITY; k];
    }
    let dim = centers.ncols();
    if centers.is_standard_layout() {
        if let Some(slice) = centers.as_slice() {
            return (0..k)
                .into_par_iter()
                .map(|center_idx| {
                    let offset = center_idx * dim;
                    let center = &slice[offset..offset + dim];
                    let mut best = f32::INFINITY;
                    for other_idx in 0..k {
                        if other_idx == center_idx {
                            continue;
                        }
                        let other_offset = other_idx * dim;
                        let distance =
                            l2_distance_slice(center, &slice[other_offset..other_offset + dim]);
                        if distance < best {
                            best = distance;
                        }
                    }
                    0.5 * best.sqrt()
                })
                .collect();
        }
    }
    (0..k)
        .into_par_iter()
        .map(|center_idx| {
            let center = centers.row(center_idx);
            let mut best = f32::INFINITY;
            for other_idx in 0..k {
                if other_idx == center_idx {
                    continue;
                }
                let distance = l2_distance(center, centers.row(other_idx));
                if distance < best {
                    best = distance;
                }
            }
            0.5 * best.sqrt()
        })
        .collect()
}

fn update_centers_from_labels(
    data: ArrayView2<'_, f32>,
    labels: &[usize],
    distances: &[f32],
    mut centers: ndarray::ArrayViewMut2<'_, f32>,
    spherical: bool,
    scratch: &mut DenseUpdateScratch,
) {
    let k = centers.nrows();
    let dim = centers.ncols();
    let (sums, counts) = if let Some(data_slice) = data.as_slice() {
        dense_center_sums_from_slices(data_slice, labels, k, dim, scratch)
    } else {
        dense_center_sums_from_view(data, labels, k, dim, scratch)
    };

    for center_idx in 0..k {
        let count = counts[center_idx];
        if count == 0 {
            continue;
        }
        let offset = center_idx * dim;
        let scale = 1.0 / count as f32;
        for feature in 0..dim {
            centers[[center_idx, feature]] = sums[offset + feature] * scale;
        }
    }
    reseed_empty_centers(data, labels, distances, &counts, centers.view_mut());
    if spherical {
        for mut row in centers.outer_iter_mut() {
            normalize_row_in_place(row.as_slice_mut().expect("contiguous center row"));
        }
    }
}

fn dense_center_sums_from_slices<'a>(
    data: &[f32],
    labels: &[usize],
    k: usize,
    dim: usize,
    scratch: &'a mut DenseUpdateScratch,
) -> (&'a [f32], &'a [usize]) {
    if dense_center_update_sharded_enabled(labels.len(), k, dim) {
        return dense_center_sums_sharded_from_slices(data, labels, k, dim, scratch);
    }
    let chunk_rows = center_update_chunk_rows(labels.len(), k, dim);
    let chunks = labels.len().div_ceil(chunk_rows);
    scratch.ensure_chunk_buffers(chunks, k, dim);
    {
        let local_sums = &mut scratch.local_sums;
        let local_counts = &mut scratch.local_counts;
        local_sums
            .par_iter_mut()
            .zip(local_counts.par_iter_mut())
            .take(chunks)
            .enumerate()
            .for_each(|(chunk_idx, (sum, count))| {
                sum.fill(0.0);
                count.fill(0);
                let start = chunk_idx * chunk_rows;
                let end = (start + chunk_rows).min(labels.len());
                let row_chunk = &data[start * dim..end * dim];
                let label_chunk = &labels[start..end];
                for (lane, &label) in label_chunk.iter().enumerate() {
                    count[label] += 1;
                    let offset = label * dim;
                    let row = &row_chunk[lane * dim..(lane + 1) * dim];
                    add_assign(&mut sum[offset..offset + dim], row);
                }
            });
    }
    scratch.reduce_chunk_buffers(chunks, k, dim);
    (&scratch.sums, &scratch.counts)
}

fn dense_center_sums_from_view<'a>(
    data: ArrayView2<'_, f32>,
    labels: &[usize],
    k: usize,
    dim: usize,
    scratch: &'a mut DenseUpdateScratch,
) -> (&'a [f32], &'a [usize]) {
    if dense_center_update_sharded_enabled(labels.len(), k, dim) {
        return dense_center_sums_sharded_from_view(data, labels, k, dim, scratch);
    }
    let chunk_rows = center_update_chunk_rows(labels.len(), k, dim);
    let chunks = labels.len().div_ceil(chunk_rows);
    scratch.ensure_chunk_buffers(chunks, k, dim);
    {
        let local_sums = &mut scratch.local_sums;
        let local_counts = &mut scratch.local_counts;
        local_sums
            .par_iter_mut()
            .zip(local_counts.par_iter_mut())
            .take(chunks)
            .enumerate()
            .for_each(|(chunk_idx, (sum, count))| {
                sum.fill(0.0);
                count.fill(0);
                let row_start = chunk_idx * chunk_rows;
                let row_end = (row_start + chunk_rows).min(labels.len());
                for (lane, &label) in labels[row_start..row_end].iter().enumerate() {
                    count[label] += 1;
                    let row = data.row(row_start + lane);
                    let offset = label * dim;
                    for feature in 0..dim {
                        sum[offset + feature] += row[feature];
                    }
                }
            });
    }
    scratch.reduce_chunk_buffers(chunks, k, dim);
    (&scratch.sums, &scratch.counts)
}

fn dense_center_sums_sharded_from_slices<'a>(
    data: &[f32],
    labels: &[usize],
    k: usize,
    dim: usize,
    scratch: &'a mut DenseUpdateScratch,
) -> (&'a [f32], &'a [usize]) {
    debug_assert_eq!(data.len(), labels.len() * dim);
    let center_chunk = center_update_shard_centers(k);
    scratch.ensure_global(k, dim);
    scratch.clear_global();
    {
        let sums = &mut scratch.sums;
        let counts = &mut scratch.counts;
        sums.par_chunks_mut(center_chunk * dim)
            .zip(counts.par_chunks_mut(center_chunk))
            .enumerate()
            .for_each(|(shard_idx, (sum_shard, count_shard))| {
                let center_start = shard_idx * center_chunk;
                let center_stop = center_start + count_shard.len();
                for (row_idx, &label) in labels.iter().enumerate() {
                    if label < center_start || label >= center_stop {
                        continue;
                    }
                    let local_center = label - center_start;
                    count_shard[local_center] += 1;
                    let sum_offset = local_center * dim;
                    let row_offset = row_idx * dim;
                    add_assign(
                        &mut sum_shard[sum_offset..sum_offset + dim],
                        &data[row_offset..row_offset + dim],
                    );
                }
            });
    }
    (&scratch.sums, &scratch.counts)
}

fn dense_center_sums_sharded_from_view<'a>(
    data: ArrayView2<'_, f32>,
    labels: &[usize],
    k: usize,
    dim: usize,
    scratch: &'a mut DenseUpdateScratch,
) -> (&'a [f32], &'a [usize]) {
    let center_chunk = center_update_shard_centers(k);
    scratch.ensure_global(k, dim);
    scratch.clear_global();
    {
        let sums = &mut scratch.sums;
        let counts = &mut scratch.counts;
        sums.par_chunks_mut(center_chunk * dim)
            .zip(counts.par_chunks_mut(center_chunk))
            .enumerate()
            .for_each(|(shard_idx, (sum_shard, count_shard))| {
                let center_start = shard_idx * center_chunk;
                let center_stop = center_start + count_shard.len();
                for (row_idx, &label) in labels.iter().enumerate() {
                    if label < center_start || label >= center_stop {
                        continue;
                    }
                    let local_center = label - center_start;
                    count_shard[local_center] += 1;
                    let sum_offset = local_center * dim;
                    let row = data.row(row_idx);
                    for feature in 0..dim {
                        sum_shard[sum_offset + feature] += row[feature];
                    }
                }
            });
    }
    (&scratch.sums, &scratch.counts)
}

fn dense_center_update_sharded_enabled(rows: usize, k: usize, dim: usize) -> bool {
    if rows == 0 || k == 0 || dim == 0 {
        return false;
    }
    let mode = std::env::var("CLOSTERA_DENSE_UPDATE")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .replace('-', "")
        .replace('_', "");
    if matches!(mode.as_str(), "local" | "chunked" | "reduce") {
        return false;
    }
    if matches!(mode.as_str(), "sharded" | "shard" | "centroid") {
        return true;
    }
    if !matches!(mode.as_str(), "" | "auto" | "adaptive") {
        return false;
    }
    let accum_bytes = k
        .saturating_mul(dim)
        .saturating_mul(std::mem::size_of::<f32>())
        .saturating_add(k.saturating_mul(std::mem::size_of::<usize>()));
    rows >= UPDATE_SHARDED_MIN_ROWS && accum_bytes >= UPDATE_SHARDED_MIN_ACCUM_BYTES
}

fn center_update_shard_centers(k: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    k.div_ceil(threads).max(1)
}

fn center_update_chunk_rows(rows: usize, k: usize, dim: usize) -> usize {
    if rows == 0 {
        return 1;
    }
    let accum_bytes = k
        .saturating_mul(dim)
        .saturating_mul(std::mem::size_of::<f32>())
        .saturating_add(k.saturating_mul(std::mem::size_of::<usize>()));
    if accum_bytes < UPDATE_LARGE_ACCUM_BYTES {
        return UPDATE_CHUNK_ROWS.min(rows).max(1);
    }
    let target_tasks = rayon::current_num_threads()
        .saturating_mul(UPDATE_TASKS_PER_THREAD)
        .max(1);
    rows.div_ceil(target_tasks).max(UPDATE_CHUNK_ROWS).min(rows)
}

fn reseed_empty_centers(
    data: ArrayView2<'_, f32>,
    labels: &[usize],
    distances: &[f32],
    counts: &[usize],
    mut centers: ndarray::ArrayViewMut2<'_, f32>,
) {
    let empty: Vec<usize> = counts
        .iter()
        .enumerate()
        .filter_map(|(center_idx, &count)| (count == 0).then_some(center_idx))
        .collect();
    if empty.is_empty() {
        return;
    }
    let mut candidates: Vec<(f32, usize)> = Vec::with_capacity(empty.len());
    for (row_idx, &distance) in distances.iter().enumerate() {
        if !distance.is_finite() || counts[labels[row_idx]] <= 1 {
            continue;
        }
        if candidates.len() < empty.len() {
            candidates.push((distance, row_idx));
            continue;
        }
        if let Some((min_idx, &(min_distance, _))) = candidates
            .iter()
            .enumerate()
            .min_by(|left, right| left.1.0.total_cmp(&right.1.0))
        {
            if distance > min_distance {
                candidates[min_idx] = (distance, row_idx);
            }
        }
    }
    candidates.sort_unstable_by(|left, right| right.0.total_cmp(&left.0));
    for (center_idx, (_, row_idx)) in empty.into_iter().zip(candidates.into_iter()) {
        centers.row_mut(center_idx).assign(&data.row(row_idx));
    }
}

fn normalize_centers_in_place(centers: &mut Array2<f32>) {
    for mut row in centers.outer_iter_mut() {
        normalize_row_in_place(row.as_slice_mut().expect("contiguous center row"));
    }
}

fn normalize_row_in_place(row: &mut [f32]) {
    let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm <= f32::EPSILON {
        return;
    }
    for value in row {
        *value /= norm;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn dense_kmeans_recovers_simple_clusters() {
        let mut data = Array2::<f32>::zeros((80, 4));
        for row in 0..40 {
            for feature in 0..4 {
                data[[row, feature]] = -2.0;
            }
        }
        for row in 40..80 {
            for feature in 0..4 {
                data[[row, feature]] = 2.0;
            }
        }
        let mut kmeans =
            DenseKMeans::new(2, 8, 7, false, InitMethod::KMeansPlusPlus, false, false).unwrap();
        kmeans.fit(data.view()).unwrap();
        assert_eq!(kmeans.labels().len(), 80);
        assert_eq!(kmeans.centers().unwrap().nrows(), 2);
        assert!(kmeans.inertia_history().last().copied().unwrap() < 1.0e-4);
    }

    #[test]
    fn early_abandon_assignment_matches_full_dense_assignment() {
        let rows = 257;
        let dim = 73;
        let k = 17;
        let mut data = Array2::<f32>::zeros((rows, dim));
        for row in 0..rows {
            for feature in 0..dim {
                data[[row, feature]] = ((row * 31 + feature * 17) % 127) as f32 / 19.0;
            }
        }
        let mut centers = Array2::<f32>::zeros((k, dim));
        for center in 0..k {
            for feature in 0..dim {
                centers[[center, feature]] = ((center * 29 + feature * 11) % 113) as f32 / 23.0;
            }
        }
        let mut expected_labels = vec![0usize; rows];
        let mut expected_distances = vec![0.0f32; rows];
        assign_dense_slices_into(
            data.as_slice().unwrap(),
            centers.as_slice().unwrap(),
            rows,
            k,
            dim,
            false,
            &mut expected_labels,
            &mut expected_distances,
        );

        let mut labels = (0..rows).map(|row| (row * 7) % k).collect::<Vec<_>>();
        let mut distances = vec![0.0f32; rows];
        assign_dense_early_abandon_into(data.view(), centers.view(), &mut labels, &mut distances);

        assert_eq!(labels, expected_labels);
        for (actual, expected) in distances.iter().zip(expected_distances.iter()) {
            assert!(
                (actual - expected).abs() <= expected.abs().max(1.0) * 1.0e-5,
                "{actual} != {expected}"
            );
        }
    }

    #[test]
    fn sharded_dense_center_sums_match_chunked_reference() {
        let rows = 127;
        let dim = 11;
        let k = 7;
        let mut data = Array2::<f32>::zeros((rows, dim));
        for row in 0..rows {
            for feature in 0..dim {
                data[[row, feature]] = ((row * 17 + feature * 23) % 101) as f32 / 37.0;
            }
        }
        let labels = (0..rows).map(|row| (row * 5 + 3) % k).collect::<Vec<_>>();
        let mut expected_scratch = DenseUpdateScratch::new(k, dim);
        let (expected_sums, expected_counts) = dense_center_sums_from_slices(
            data.as_slice().unwrap(),
            &labels,
            k,
            dim,
            &mut expected_scratch,
        );
        let expected_sums = expected_sums.to_vec();
        let expected_counts = expected_counts.to_vec();
        let mut actual_scratch = DenseUpdateScratch::new(k, dim);
        let (actual_sums, actual_counts) = dense_center_sums_sharded_from_slices(
            data.as_slice().unwrap(),
            &labels,
            k,
            dim,
            &mut actual_scratch,
        );
        let actual_sums = actual_sums.to_vec();
        let actual_counts = actual_counts.to_vec();
        let mut view_scratch = DenseUpdateScratch::new(k, dim);
        let (view_sums, view_counts) =
            dense_center_sums_sharded_from_view(data.view(), &labels, k, dim, &mut view_scratch);
        let view_sums = view_sums.to_vec();
        let view_counts = view_counts.to_vec();

        assert_eq!(actual_counts, expected_counts);
        assert_eq!(view_counts, expected_counts);
        for ((actual, expected), via_view) in actual_sums
            .iter()
            .zip(expected_sums.iter())
            .zip(view_sums.iter())
        {
            assert!((actual - expected).abs() <= 1.0e-5);
            assert!((via_view - expected).abs() <= 1.0e-5);
        }
    }

    #[cfg(any(feature = "openblas-system", feature = "openblas-static"))]
    #[test]
    fn dense_blas_assignment_matches_scalar_assignment() {
        let rows = 512;
        let dim = 1024;
        let k = DENSE_BLAS_MIN_K_L2;
        let mut centers = Array2::<f32>::zeros((k, dim));
        for center in 0..k {
            for feature in 0..dim {
                centers[[center, feature]] =
                    center as f32 * 0.2 + ((center * 29 + feature * 13) % 101) as f32 * 0.001;
            }
        }
        let mut data = Array2::<f32>::zeros((rows, dim));
        for row in 0..rows {
            let center = row % k;
            for feature in 0..dim {
                data[[row, feature]] =
                    centers[[center, feature]] + ((row * 31 + feature * 17) % 97) as f32 * 0.0001;
            }
        }

        let row_norms = squared_row_norms(data.view());
        let center_norms = center_squared_norms(centers.view());
        let mut scalar_labels = vec![0usize; rows];
        let mut scalar_distances = vec![0.0f32; rows];
        assign_dense_slices_into(
            data.as_slice().unwrap(),
            centers.as_slice().unwrap(),
            rows,
            k,
            dim,
            false,
            &mut scalar_labels,
            &mut scalar_distances,
        );

        let mut blas_labels = vec![0usize; rows];
        let mut blas_distances = vec![0.0f32; rows];
        assert!(assign_dense_blas_into(
            data.view(),
            centers.view(),
            Some(&row_norms),
            Some(&center_norms),
            false,
            &mut blas_labels,
            &mut blas_distances,
        ));

        assert_eq!(blas_labels, scalar_labels);
        for (actual, expected) in blas_distances.iter().zip(scalar_distances.iter()) {
            assert!(
                actual.is_finite() && *actual >= 0.0,
                "BLAS distance must be finite and non-negative: {actual}"
            );
            let _ = expected;
        }
    }
}
