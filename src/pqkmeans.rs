use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ndarray::{Array2, Array3, ArrayView1, ArrayView2, ArrayView3, ArrayViewMut2};
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::error::{Result, invalid_argument};
use crate::flash::{assign_l2_flash_into, flash_exact_enabled};
use crate::math::{apply_rotation, apply_rotation_into, argmin_slice};
use crate::pdx::{PdxMatrix, pdx_exact_enabled, pdx_pruning_enabled};
use crate::pq4::{
    PackedPq4Codes, QuantizedPq4LookupTables, assign_pq4_lookup_into,
    assign_pq4_lookup_quantized_reusing_into, pq4_fastscan_enabled, selected_pq4_scan_cluster,
};
use crate::simd::{
    DistanceKernel, add_assign, nearest_l2_center_any, scaled_add_assign, select_lookup_min,
};

const EARLY_STOPPING_MIN_ITERATIONS: usize = 3;
const EARLY_STOPPING_PATIENCE: usize = 2;
const EARLY_STOPPING_RELATIVE_TOLERANCE: f64 = 1.0e-4;
const DENSE_CENTER_PAR_MIN_ROWS: usize = 1024;
const DENSE_CENTER_PAR_CHUNK_ROWS: usize = 256;
const ASSIGN_CHUNK_ROWS: usize = 256;
const LOOKUP_BUILD_ROW_CHUNK: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InitMethod {
    FarthestFirst,
    KMeansPlusPlus,
    Random,
}

impl InitMethod {
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().replace('_', "-").as_str() {
            "farthest-first" | "farthest" | "deterministic" => Ok(Self::FarthestFirst),
            "kmeans++" | "k-means++" | "pq-kmeans++" | "pq-kmeans-plus-plus" => {
                Ok(Self::KMeansPlusPlus)
            }
            "random" => Ok(Self::Random),
            _ => Err(invalid_argument(format!(
                "unsupported init '{name}'; expected one of farthest_first, kmeans++, random"
            ))),
        }
    }
}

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

#[derive(Debug)]
struct AssignmentBuffers {
    labels: Vec<usize>,
    distances: Vec<f32>,
    lookup_tables: Vec<f32>,
    centers_pq: Array2<f32>,
    pq4_quantized_lookup_tables: QuantizedPq4LookupTables,
    label_buckets: LabelBucketBuffers,
}

impl AssignmentBuffers {
    fn new(rows: usize) -> Self {
        Self {
            labels: vec![0usize; rows],
            distances: vec![0.0f32; rows],
            lookup_tables: Vec::new(),
            centers_pq: Array2::<f32>::zeros((0, 0)),
            pq4_quantized_lookup_tables: QuantizedPq4LookupTables::new(),
            label_buckets: LabelBucketBuffers::new(),
        }
    }

    fn ensure_len(&mut self, rows: usize) {
        if self.labels.len() != rows {
            self.labels.resize(rows, 0);
        }
        if self.distances.len() != rows {
            self.distances.resize(rows, 0.0);
        }
    }

    fn into_labels(self) -> Vec<usize> {
        self.labels
    }
}

#[derive(Clone, Debug)]
pub struct PqKMeans {
    codewords: Array3<f32>,
    codeword_distances: Arc<[f32]>,
    rotation: Option<Array2<f32>>,
    num_subquantizers: usize,
    codebook_size: usize,
    dim: usize,
    subdim: usize,
    k: usize,
    iterations: usize,
    seed: u64,
    verbose: bool,
    lookup_table_bytes: usize,
    init_method: InitMethod,
    early_stopping: bool,
    spherical: bool,
    cluster_centers: Option<Array2<u8>>,
    dense_cluster_centers: Option<Array2<f32>>,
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
            None,
            k,
            iterations,
            seed,
            verbose,
            lookup_table_bytes,
        )
    }

    pub fn new_with_rotation(
        codewords: Array3<f32>,
        rotation: Option<Array2<f32>>,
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
            rotation,
            k,
            iterations,
            seed,
            verbose,
            lookup_table_bytes,
        )
    }

    pub fn new_with_options(
        codewords: Array3<f32>,
        rotation: Option<Array2<f32>>,
        k: usize,
        iterations: usize,
        seed: u64,
        verbose: bool,
        lookup_table_bytes: usize,
        init_method: InitMethod,
        early_stopping: bool,
    ) -> Result<Self> {
        Self::new_with_options_and_spherical(
            codewords,
            rotation,
            k,
            iterations,
            seed,
            verbose,
            lookup_table_bytes,
            init_method,
            early_stopping,
            false,
        )
    }

    pub fn new_with_options_and_spherical(
        codewords: Array3<f32>,
        rotation: Option<Array2<f32>>,
        k: usize,
        iterations: usize,
        seed: u64,
        verbose: bool,
        lookup_table_bytes: usize,
        init_method: InitMethod,
        early_stopping: bool,
        spherical: bool,
    ) -> Result<Self> {
        let codeword_distances = Arc::<[f32]>::from(compute_codeword_distances(codewords.view()));
        Self::with_codeword_distances_and_options(
            codewords,
            codeword_distances,
            rotation,
            k,
            iterations,
            seed,
            verbose,
            lookup_table_bytes,
            init_method,
            early_stopping,
            spherical,
        )
    }

    pub(crate) fn with_codeword_distances(
        codewords: Array3<f32>,
        codeword_distances: Arc<[f32]>,
        rotation: Option<Array2<f32>>,
        k: usize,
        iterations: usize,
        seed: u64,
        verbose: bool,
        lookup_table_bytes: usize,
    ) -> Result<Self> {
        Self::with_codeword_distances_and_options(
            codewords,
            codeword_distances,
            rotation,
            k,
            iterations,
            seed,
            verbose,
            lookup_table_bytes,
            InitMethod::FarthestFirst,
            false,
            false,
        )
    }

    pub(crate) fn with_codeword_distances_and_options(
        codewords: Array3<f32>,
        codeword_distances: Arc<[f32]>,
        rotation: Option<Array2<f32>>,
        k: usize,
        iterations: usize,
        seed: u64,
        verbose: bool,
        lookup_table_bytes: usize,
        init_method: InitMethod,
        early_stopping: bool,
        spherical: bool,
    ) -> Result<Self> {
        let (m, ks, ds) = codewords.dim();
        if m == 0 || ks == 0 || ds == 0 {
            return Err(invalid_argument("codewords must have shape (M, Ks, Ds)"));
        }
        if ks > 256 {
            return Err(invalid_argument("codebook_size above 256 is not supported"));
        }
        if let Some(rotation_matrix) = rotation.as_ref() {
            if rotation_matrix.nrows() != m * ds || rotation_matrix.ncols() != m * ds {
                return Err(invalid_argument(
                    "rotation must be square and match the codeword dimensionality",
                ));
            }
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
            rotation,
            num_subquantizers: m,
            codebook_size: ks,
            dim: m * ds,
            subdim: ds,
            k,
            iterations,
            seed,
            verbose,
            lookup_table_bytes,
            init_method,
            early_stopping,
            spherical,
            cluster_centers: None,
            dense_cluster_centers: None,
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
        let packed_pq4 = self.pack_pq4_codes(codes_slice, codes.nrows())?;
        let mut centers = self.initialize_centers(codes_slice, codes.nrows())?;
        if profile.enabled {
            FitProfile::add_duration(&mut profile.init_seconds, profile_start);
        }
        self.inertia_history.clear();
        let mut assignment = AssignmentBuffers::new(codes.nrows());

        for iteration in 0..self.iterations {
            self.assign_codes_into(
                codes,
                centers.view(),
                &mut profile,
                packed_pq4.as_ref(),
                &mut assignment,
            )?;
            let inertia = assignment
                .distances
                .iter()
                .copied()
                .map(f64::from)
                .sum::<f64>()
                / codes.nrows() as f64;
            self.inertia_history.push(inertia);

            if self.verbose {
                eprintln!("iteration={} inertia={:.6}", iteration, inertia);
            }

            if self.early_stopping_reached() {
                break;
            }

            if iteration + 1 != self.iterations {
                self.update_centers(
                    codes,
                    &assignment.labels,
                    &assignment.distances,
                    &mut centers,
                    &mut assignment.label_buckets,
                    &mut profile,
                )?;
            }
        }

        self.labels = assignment.labels;
        self.cluster_centers = Some(centers);
        self.dense_cluster_centers = None;
        profile.emit(codes.nrows(), self.k, self.inertia_history.len());
        Ok(())
    }

    pub fn fit_adc(&mut self, codes: ArrayView2<'_, u8>) -> Result<()> {
        self.validate_codes(codes)?;
        if codes.nrows() < self.k {
            return Err(invalid_argument("number of rows must be at least k"));
        }

        let codes_slice = codes
            .as_slice()
            .ok_or_else(|| invalid_argument("code matrix must be C-contiguous"))?;
        let center_indices = self.initialize_center_indices(codes_slice, codes.nrows())?;
        let mut centers_pq = self.decode_center_indices_to_pq(codes_slice, &center_indices)?;
        if self.spherical {
            self.normalize_dense_centers_in_place(&mut centers_pq)?;
        }
        let packed_pq4 = self.pack_pq4_codes(codes_slice, codes.nrows())?;
        self.inertia_history.clear();
        let mut assignment = AssignmentBuffers::new(codes.nrows());

        for iteration in 0..self.iterations {
            self.assign_adc_into(
                codes,
                centers_pq.view(),
                packed_pq4.as_ref(),
                &mut assignment,
            )?;
            let inertia = assignment
                .distances
                .iter()
                .copied()
                .map(f64::from)
                .sum::<f64>()
                / codes.nrows() as f64;
            self.inertia_history.push(inertia);

            if self.verbose {
                eprintln!("iteration={} adc_inertia={:.6}", iteration, inertia);
            }

            if self.early_stopping_reached() {
                break;
            }

            if iteration + 1 != self.iterations {
                self.update_dense_centers_from_codes(
                    codes_slice,
                    codes.nrows(),
                    &assignment.labels,
                    &assignment.distances,
                    &mut centers_pq,
                    &mut assignment.label_buckets,
                )?;
                if self.spherical {
                    self.normalize_dense_centers_in_place(&mut centers_pq)?;
                }
            }
        }

        self.labels = assignment.labels;
        self.store_dense_centers_from_pq(centers_pq.view())?;
        Ok(())
    }

    pub fn fit_hybrid(
        &mut self,
        codes: ArrayView2<'_, u8>,
        vectors: ArrayView2<'_, f32>,
        refine_exact_top_l: usize,
    ) -> Result<()> {
        self.validate_codes(codes)?;
        self.validate_vectors(vectors, codes.nrows())?;
        if refine_exact_top_l == 0 {
            return Err(invalid_argument(
                "refine_exact_top_l must be greater than zero",
            ));
        }
        if codes.nrows() < self.k {
            return Err(invalid_argument("number of rows must be at least k"));
        }

        let codes_slice = codes
            .as_slice()
            .ok_or_else(|| invalid_argument("code matrix must be C-contiguous"))?;
        let vector_slice = vectors
            .as_slice()
            .ok_or_else(|| invalid_argument("input vectors must be C-contiguous"))?;
        let center_indices = self.initialize_center_indices(codes_slice, codes.nrows())?;
        let mut centers_raw = self.take_raw_center_rows(vectors, &center_indices)?;
        if self.spherical {
            self.normalize_dense_centers_in_place(&mut centers_raw)?;
        }
        let packed_pq4 = self.pack_pq4_codes(codes_slice, codes.nrows())?;
        let pdx_vectors = if pdx_exact_enabled() {
            Some(PdxMatrix::from_row_major(
                vector_slice,
                vectors.nrows(),
                self.dim,
            )?)
        } else {
            None
        };
        self.inertia_history.clear();
        let mut assignment = AssignmentBuffers::new(codes.nrows());

        for iteration in 0..self.iterations {
            self.assign_hybrid_into(
                codes,
                vectors,
                centers_raw.view(),
                refine_exact_top_l,
                packed_pq4.as_ref(),
                pdx_vectors.as_ref(),
                &mut assignment,
            )?;
            let inertia = assignment
                .distances
                .iter()
                .copied()
                .map(f64::from)
                .sum::<f64>()
                / codes.nrows() as f64;
            self.inertia_history.push(inertia);

            if self.verbose {
                eprintln!("iteration={} hybrid_inertia={:.6}", iteration, inertia);
            }

            if self.early_stopping_reached() {
                break;
            }

            if iteration + 1 != self.iterations {
                self.update_dense_centers_from_vectors(
                    vectors,
                    &assignment.labels,
                    &assignment.distances,
                    &mut centers_raw,
                    &mut assignment.label_buckets,
                )?;
                if self.spherical {
                    self.normalize_dense_centers_in_place(&mut centers_raw)?;
                }
            }
        }

        self.labels = assignment.labels;
        self.store_dense_centers_raw(centers_raw)?;
        Ok(())
    }

    pub fn predict(&self, codes: ArrayView2<'_, u8>) -> Result<Vec<usize>> {
        self.validate_codes(codes)?;
        let centers = self
            .cluster_centers
            .as_ref()
            .ok_or_else(|| invalid_argument("cluster centers are not initialized"))?;
        let mut profile = FitProfile::default();
        let code_slice = codes
            .as_slice()
            .ok_or_else(|| invalid_argument("code matrix must be C-contiguous"))?;
        let packed_pq4 = self.pack_pq4_codes(code_slice, codes.nrows())?;
        let mut assignment = AssignmentBuffers::new(codes.nrows());
        self.assign_codes_into(
            codes,
            centers.view(),
            &mut profile,
            packed_pq4.as_ref(),
            &mut assignment,
        )?;
        Ok(assignment.into_labels())
    }

    pub fn predict_adc(&self, codes: ArrayView2<'_, u8>) -> Result<Vec<usize>> {
        self.validate_codes(codes)?;
        let centers_raw = self
            .dense_cluster_centers
            .as_ref()
            .ok_or_else(|| invalid_argument("dense cluster centers are not initialized"))?;
        let centers_pq = self.centers_to_pq_space(centers_raw.view())?;
        let code_slice = codes
            .as_slice()
            .ok_or_else(|| invalid_argument("code matrix must be C-contiguous"))?;
        let packed_pq4 = self.pack_pq4_codes(code_slice, codes.nrows())?;
        let mut assignment = AssignmentBuffers::new(codes.nrows());
        self.assign_adc_into(
            codes,
            centers_pq.view(),
            packed_pq4.as_ref(),
            &mut assignment,
        )?;
        Ok(assignment.into_labels())
    }

    pub fn predict_hybrid(
        &self,
        codes: ArrayView2<'_, u8>,
        vectors: ArrayView2<'_, f32>,
        refine_exact_top_l: usize,
    ) -> Result<Vec<usize>> {
        self.validate_codes(codes)?;
        self.validate_vectors(vectors, codes.nrows())?;
        if refine_exact_top_l == 0 {
            return Err(invalid_argument(
                "refine_exact_top_l must be greater than zero",
            ));
        }
        let centers_raw = self
            .dense_cluster_centers
            .as_ref()
            .ok_or_else(|| invalid_argument("dense cluster centers are not initialized"))?;
        let code_slice = codes
            .as_slice()
            .ok_or_else(|| invalid_argument("code matrix must be C-contiguous"))?;
        let vector_slice = vectors
            .as_slice()
            .ok_or_else(|| invalid_argument("input vectors must be C-contiguous"))?;
        let packed_pq4 = self.pack_pq4_codes(code_slice, codes.nrows())?;
        let pdx_vectors = if pdx_exact_enabled() {
            Some(PdxMatrix::from_row_major(
                vector_slice,
                vectors.nrows(),
                self.dim,
            )?)
        } else {
            None
        };
        let mut assignment = AssignmentBuffers::new(codes.nrows());
        self.assign_hybrid_into(
            codes,
            vectors,
            centers_raw.view(),
            refine_exact_top_l,
            packed_pq4.as_ref(),
            pdx_vectors.as_ref(),
            &mut assignment,
        )?;
        Ok(assignment.into_labels())
    }

    pub fn set_cluster_centers(&mut self, centers: Array2<u8>) -> Result<()> {
        if centers.nrows() != self.k || centers.ncols() != self.num_subquantizers {
            return Err(invalid_argument(
                "cluster center shape does not match the model",
            ));
        }
        self.cluster_centers = Some(centers);
        self.dense_cluster_centers = None;
        Ok(())
    }

    pub fn set_dense_cluster_centers(&mut self, centers: Array2<f32>) -> Result<()> {
        if centers.nrows() != self.k || centers.ncols() != self.dim {
            return Err(invalid_argument(
                "dense cluster center shape does not match the model",
            ));
        }
        self.store_dense_centers_raw(centers)
    }

    pub fn cluster_centers(&self) -> Result<&Array2<u8>> {
        self.cluster_centers
            .as_ref()
            .ok_or_else(|| invalid_argument("cluster centers are not initialized"))
    }

    pub fn dense_cluster_centers(&self) -> Result<&Array2<f32>> {
        self.dense_cluster_centers
            .as_ref()
            .ok_or_else(|| invalid_argument("dense cluster centers are not initialized"))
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

    fn validate_vectors(&self, vectors: ArrayView2<'_, f32>, expected_rows: usize) -> Result<()> {
        if vectors.nrows() != expected_rows {
            return Err(invalid_argument(
                "vector row count must match code row count",
            ));
        }
        if vectors.ncols() != self.dim {
            return Err(invalid_argument(
                "vector dimensionality does not match codewords",
            ));
        }
        Ok(())
    }

    fn initialize_centers(&self, codes: &[u8], rows: usize) -> Result<Array2<u8>> {
        let selected = self.initialize_center_indices(codes, rows)?;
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

    fn initialize_center_indices(&self, codes: &[u8], rows: usize) -> Result<Vec<usize>> {
        match self.init_method {
            InitMethod::FarthestFirst => self.initialize_farthest_first_indices(codes, rows),
            InitMethod::KMeansPlusPlus => self.initialize_kmeans_plus_plus_indices(codes, rows),
            InitMethod::Random => self.initialize_random_indices(rows),
        }
    }

    fn initialize_random_indices(&self, rows: usize) -> Result<Vec<usize>> {
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        let mut candidate_indices: Vec<usize> = (0..rows).collect();
        candidate_indices.shuffle(&mut rng);
        Ok(candidate_indices.into_iter().take(self.k).collect())
    }

    fn initialize_farthest_first_indices(&self, codes: &[u8], rows: usize) -> Result<Vec<usize>> {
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

        Ok(selected)
    }

    fn initialize_kmeans_plus_plus_indices(&self, codes: &[u8], rows: usize) -> Result<Vec<usize>> {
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
            let next = choose_weighted_distance_index(&mut rng, &min_distances)
                .or_else(|| {
                    min_distances
                        .iter()
                        .enumerate()
                        .max_by(|(_, left), (_, right)| {
                            left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .map(|(row_idx, _)| row_idx)
                })
                .ok_or_else(|| invalid_argument("failed to choose an initial cluster center"))?;
            selected.push(next);
            min_distances[next] = -1.0;
            let center_lookup =
                self.build_center_lookup(row_slice(codes, next, self.num_subquantizers));
            self.update_min_distances(codes, &center_lookup, &mut min_distances);
        }

        Ok(selected)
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

    fn assign_codes_into(
        &self,
        codes: ArrayView2<'_, u8>,
        centers: ArrayView2<'_, u8>,
        profile: &mut FitProfile,
        packed_pq4: Option<&PackedPq4Codes>,
        assignment: &mut AssignmentBuffers,
    ) -> Result<()> {
        let code_slice = codes
            .as_slice()
            .ok_or_else(|| invalid_argument("code matrix must be C-contiguous"))?;
        let center_slice = centers
            .as_slice()
            .ok_or_else(|| invalid_argument("cluster centers must be C-contiguous"))?;
        assignment.ensure_len(codes.nrows());
        let assign_start = profile.enabled.then(Instant::now);
        let build_lookup_start = profile.enabled.then(Instant::now);
        if self.build_lookup_tables_into(center_slice, &mut assignment.lookup_tables) {
            if let Some(start) = build_lookup_start {
                FitProfile::add_duration(&mut profile.assign_build_lookup_seconds, start);
            }
            let eval_start = profile.enabled.then(Instant::now);
            if let Some(packed) = packed_pq4 {
                if pq4_fastscan_enabled() {
                    if assign_pq4_lookup_quantized_reusing_into(
                        packed,
                        &assignment.lookup_tables,
                        self.k,
                        &mut assignment.pq4_quantized_lookup_tables,
                        &mut assignment.labels,
                        &mut assignment.distances,
                    )
                    .is_none()
                    {
                        assign_pq4_lookup_into(
                            packed,
                            &assignment.lookup_tables,
                            self.k,
                            &mut assignment.labels,
                            &mut assignment.distances,
                        );
                    }
                } else {
                    assign_pq4_lookup_into(
                        packed,
                        &assignment.lookup_tables,
                        self.k,
                        &mut assignment.labels,
                        &mut assignment.distances,
                    );
                }
            } else {
                assign_with_lookup_into(
                    code_slice,
                    &assignment.lookup_tables,
                    codes.nrows(),
                    self.num_subquantizers,
                    self.codebook_size,
                    self.k,
                    &mut assignment.labels,
                    &mut assignment.distances,
                );
            };
            if let Some(start) = eval_start {
                FitProfile::add_duration(&mut profile.assign_eval_seconds, start);
            }
            if let Some(start) = assign_start {
                FitProfile::add_duration(&mut profile.assign_total_seconds, start);
            }
            Ok(())
        } else {
            if let Some(start) = build_lookup_start {
                FitProfile::add_duration(&mut profile.assign_build_lookup_seconds, start);
            }
            let eval_start = profile.enabled.then(Instant::now);
            assign_direct_into(
                code_slice,
                center_slice,
                &self.codeword_distances,
                codes.nrows(),
                self.num_subquantizers,
                self.codebook_size,
                self.k,
                &mut assignment.labels,
                &mut assignment.distances,
            );
            if let Some(start) = eval_start {
                FitProfile::add_duration(&mut profile.assign_eval_seconds, start);
            }
            if let Some(start) = assign_start {
                FitProfile::add_duration(&mut profile.assign_total_seconds, start);
            }
            Ok(())
        }
    }

    fn pack_pq4_codes(&self, codes: &[u8], rows: usize) -> Result<Option<PackedPq4Codes>> {
        if self.codebook_size != 16 {
            return Ok(None);
        }
        let packed = PackedPq4Codes::pack(codes, rows, self.num_subquantizers)?;
        debug_assert_eq!(packed.rows(), rows);
        debug_assert_eq!(packed.num_subquantizers(), self.num_subquantizers);
        Ok(Some(packed))
    }

    fn build_lookup_tables_into(&self, centers: &[u8], lookup_tables: &mut Vec<f32>) -> bool {
        let bytes = self
            .num_subquantizers
            .checked_mul(self.codebook_size)
            .and_then(|value| value.checked_mul(self.k))
            .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()));
        let Some(bytes) = bytes else {
            return false;
        };
        if bytes > self.lookup_table_bytes {
            return false;
        }

        let lookup_rows = self.num_subquantizers * self.codebook_size;
        lookup_tables.resize(lookup_rows * self.k, 0.0);
        lookup_tables
            .par_chunks_mut(self.k * LOOKUP_BUILD_ROW_CHUNK)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let first_lookup_row = chunk_idx * LOOKUP_BUILD_ROW_CHUNK;
                for (local_row, target) in chunk.chunks_mut(self.k).enumerate() {
                    let lookup_row = first_lookup_row + local_row;
                    let subspace = lookup_row / self.codebook_size;
                    let query_code = lookup_row % self.codebook_size;
                    for cluster in 0..self.k {
                        let center_code =
                            centers[cluster * self.num_subquantizers + subspace] as usize;
                        target[cluster] = self.codeword_distances
                            [distance_index(subspace, query_code, center_code, self.codebook_size)];
                    }
                }
            });
        true
    }

    fn update_centers(
        &self,
        codes: ArrayView2<'_, u8>,
        labels: &[usize],
        distances: &[f32],
        centers: &mut Array2<u8>,
        bucket_scratch: &mut LabelBucketBuffers,
        profile: &mut FitProfile,
    ) -> Result<()> {
        let code_slice = codes
            .as_slice()
            .ok_or_else(|| invalid_argument("code matrix must be C-contiguous"))?;
        let update_start = profile.enabled.then(Instant::now);
        let count_start = profile.enabled.then(Instant::now);
        let buckets = bucket_scratch.build(labels, self.k);
        if let Some(start) = count_start {
            FitProfile::add_duration(&mut profile.update_counts_seconds, start);
        }

        let vote_start = profile.enabled.then(Instant::now);
        let counts_stride = self.num_subquantizers * self.codebook_size;
        let centers_slice = centers
            .as_slice_mut()
            .ok_or_else(|| invalid_argument("cluster centers must be C-contiguous"))?;
        centers_slice
            .par_chunks_mut(self.num_subquantizers)
            .enumerate()
            .for_each_init(
                || (vec![0u32; counts_stride], vec![0.0f32; self.codebook_size]),
                |(counts, scores), (cluster, center_row)| {
                    let rows = buckets.rows_for(cluster);
                    if rows.is_empty() {
                        return;
                    }

                    counts.fill(0);
                    for &row_idx in rows {
                        let row = row_slice(code_slice, row_idx, self.num_subquantizers);
                        for (subspace, &code) in row.iter().enumerate() {
                            counts[subspace * self.codebook_size + code as usize] += 1;
                        }
                    }

                    for subspace in 0..self.num_subquantizers {
                        scores.fill(0.0);
                        let count_offset = subspace * self.codebook_size;
                        let count_row = &counts[count_offset..count_offset + self.codebook_size];
                        let distance_offset = subspace * self.codebook_size * self.codebook_size;
                        for (query_code, &count) in count_row.iter().enumerate() {
                            if count == 0 {
                                continue;
                            }
                            let row_start = distance_offset + query_code * self.codebook_size;
                            let distance_row =
                                &self.codeword_distances[row_start..row_start + self.codebook_size];
                            scaled_add_assign(scores, distance_row, count as f32);
                        }

                        let (best_code, _) = argmin_slice(&scores);
                        center_row[subspace] = best_code as u8;
                    }
                },
            );
        if let Some(start) = vote_start {
            FitProfile::add_duration(&mut profile.update_vote_seconds, start);
        }

        let empty_clusters: Vec<usize> = buckets
            .sizes
            .iter()
            .enumerate()
            .filter_map(|(cluster, &size)| (size == 0).then_some(cluster))
            .collect();
        if empty_clusters.is_empty() {
            if let Some(start) = update_start {
                FitProfile::add_duration(&mut profile.update_total_seconds, start);
            }
            return Ok(());
        }

        let reseed_start = profile.enabled.then(Instant::now);
        let farthest_points = select_farthest_rows(distances, empty_clusters.len());

        for (cluster, row_idx) in empty_clusters.into_iter().zip(farthest_points.into_iter()) {
            let start = row_idx * self.num_subquantizers;
            let end = start + self.num_subquantizers;
            centers_slice[cluster * self.num_subquantizers..(cluster + 1) * self.num_subquantizers]
                .copy_from_slice(&code_slice[start..end]);
        }
        if let Some(start) = reseed_start {
            FitProfile::add_duration(&mut profile.update_reseed_seconds, start);
        }
        if let Some(start) = update_start {
            FitProfile::add_duration(&mut profile.update_total_seconds, start);
        }

        Ok(())
    }

    fn early_stopping_reached(&self) -> bool {
        if !self.early_stopping {
            return false;
        }
        let history = &self.inertia_history;
        if history.len() < EARLY_STOPPING_MIN_ITERATIONS + EARLY_STOPPING_PATIENCE {
            return false;
        }
        let start = history.len() - EARLY_STOPPING_PATIENCE;
        for index in start..history.len() {
            let previous = history[index - 1];
            let current = history[index];
            if !previous.is_finite() || !current.is_finite() {
                return false;
            }
            let improvement = previous - current;
            if improvement < 0.0 {
                return false;
            }
            let relative = improvement / previous.abs().max(f64::EPSILON);
            if relative > EARLY_STOPPING_RELATIVE_TOLERANCE {
                return false;
            }
        }
        true
    }

    fn decode_center_indices_to_pq(&self, codes: &[u8], indices: &[usize]) -> Result<Array2<f32>> {
        let mut centers = Array2::<f32>::zeros((self.k, self.dim));
        for (center_idx, &row_idx) in indices.iter().enumerate() {
            let code_row = row_slice(codes, row_idx, self.num_subquantizers);
            let mut target = centers.row_mut(center_idx);
            self.decode_code_to_pq_into(
                code_row,
                target
                    .as_slice_mut()
                    .ok_or_else(|| invalid_argument("dense center row must be C-contiguous"))?,
            )?;
        }
        Ok(centers)
    }

    fn decode_code_to_pq_into(&self, code_row: &[u8], target: &mut [f32]) -> Result<()> {
        if target.len() != self.dim {
            return Err(invalid_argument("decoded center dimensionality mismatch"));
        }
        let codewords = self
            .codewords
            .as_slice()
            .ok_or_else(|| invalid_argument("codewords are not contiguous"))?;
        for subspace in 0..self.num_subquantizers {
            let code = code_row[subspace] as usize;
            let source_offset = (subspace * self.codebook_size + code) * self.subdim;
            let target_offset = subspace * self.subdim;
            target[target_offset..target_offset + self.subdim]
                .copy_from_slice(&codewords[source_offset..source_offset + self.subdim]);
        }
        Ok(())
    }

    fn take_raw_center_rows(
        &self,
        vectors: ArrayView2<'_, f32>,
        indices: &[usize],
    ) -> Result<Array2<f32>> {
        let mut centers = Array2::<f32>::zeros((self.k, self.dim));
        for (center_idx, &row_idx) in indices.iter().enumerate() {
            centers.row_mut(center_idx).assign(&vectors.row(row_idx));
        }
        Ok(centers)
    }

    fn centers_to_pq_space(&self, centers_raw: ArrayView2<'_, f32>) -> Result<Array2<f32>> {
        if centers_raw.nrows() != self.k || centers_raw.ncols() != self.dim {
            return Err(invalid_argument(
                "dense cluster center shape does not match the model",
            ));
        }
        match self.rotation.as_ref() {
            None => Ok(centers_raw.to_owned()),
            Some(rotation) => apply_rotation(centers_raw, rotation.view()),
        }
    }

    fn centers_to_pq_space_reusing(
        &self,
        centers_raw: ArrayView2<'_, f32>,
        mut output: ArrayViewMut2<'_, f32>,
    ) -> Result<()> {
        if centers_raw.nrows() != self.k || centers_raw.ncols() != self.dim {
            return Err(invalid_argument(
                "dense cluster center shape does not match the model",
            ));
        }
        if output.nrows() != self.k || output.ncols() != self.dim {
            return Err(invalid_argument(
                "dense center workspace shape does not match the model",
            ));
        }
        match self.rotation.as_ref() {
            None => {
                output.assign(&centers_raw);
                Ok(())
            }
            Some(rotation) => apply_rotation_into(centers_raw, rotation.view(), output),
        }
    }

    fn normalize_dense_centers_in_place(&self, centers: &mut Array2<f32>) -> Result<()> {
        if centers.nrows() != self.k || centers.ncols() != self.dim {
            return Err(invalid_argument(
                "dense cluster center shape does not match the model",
            ));
        }
        let centers_slice = centers
            .as_slice_mut()
            .ok_or_else(|| invalid_argument("dense centers must be C-contiguous"))?;
        normalize_dense_rows_in_place(centers_slice, self.dim);
        Ok(())
    }

    fn centers_from_pq_space(&self, centers_pq: ArrayView2<'_, f32>) -> Result<Array2<f32>> {
        if centers_pq.nrows() != self.k || centers_pq.ncols() != self.dim {
            return Err(invalid_argument(
                "dense cluster center shape does not match the model",
            ));
        }
        match self.rotation.as_ref() {
            None => Ok(centers_pq.to_owned()),
            Some(rotation) => apply_rotation(centers_pq, rotation.t()),
        }
    }

    fn store_dense_centers_from_pq(&mut self, centers_pq: ArrayView2<'_, f32>) -> Result<()> {
        let normalized;
        let centers_pq = if self.spherical {
            normalized = {
                let mut owned = centers_pq.to_owned();
                self.normalize_dense_centers_in_place(&mut owned)?;
                owned
            };
            normalized.view()
        } else {
            centers_pq
        };
        let encoded = self.encode_centers_from_pq(centers_pq)?;
        let dense = self.centers_from_pq_space(centers_pq)?;
        self.cluster_centers = Some(encoded);
        self.dense_cluster_centers = Some(dense);
        Ok(())
    }

    fn store_dense_centers_raw(&mut self, mut centers_raw: Array2<f32>) -> Result<()> {
        if self.spherical {
            self.normalize_dense_centers_in_place(&mut centers_raw)?;
        }
        let centers_pq = self.centers_to_pq_space(centers_raw.view())?;
        let encoded = self.encode_centers_from_pq(centers_pq.view())?;
        self.cluster_centers = Some(encoded);
        self.dense_cluster_centers = Some(centers_raw);
        Ok(())
    }

    fn encode_centers_from_pq(&self, centers_pq: ArrayView2<'_, f32>) -> Result<Array2<u8>> {
        let centers = centers_pq
            .as_slice()
            .ok_or_else(|| invalid_argument("dense centers must be C-contiguous"))?;
        let codewords = self
            .codewords
            .as_slice()
            .ok_or_else(|| invalid_argument("codewords are not contiguous"))?;
        let kernel = DistanceKernel::for_subdim(self.subdim);
        let mut encoded = Array2::<u8>::zeros((self.k, self.num_subquantizers));
        let encoded_slice = encoded
            .as_slice_mut()
            .ok_or_else(|| invalid_argument("encoded centers must be C-contiguous"))?;

        encoded_slice
            .par_chunks_mut(self.num_subquantizers)
            .enumerate()
            .for_each(|(cluster, encoded_row)| {
                let center = &centers[cluster * self.dim..(cluster + 1) * self.dim];
                for subspace in 0..self.num_subquantizers {
                    let center_start = subspace * self.subdim;
                    let center_slice = &center[center_start..center_start + self.subdim];
                    let mut best_code = 0usize;
                    let mut best_distance = f32::INFINITY;
                    for code in 0..self.codebook_size {
                        let code_offset = (subspace * self.codebook_size + code) * self.subdim;
                        let codeword = &codewords[code_offset..code_offset + self.subdim];
                        let distance = kernel.distance(center_slice, codeword);
                        if distance < best_distance {
                            best_distance = distance;
                            best_code = code;
                        }
                    }
                    encoded_row[subspace] = best_code as u8;
                }
            });
        Ok(encoded)
    }

    fn build_dense_lookup_tables_into(
        &self,
        centers_pq: ArrayView2<'_, f32>,
        lookup_tables: &mut Vec<f32>,
    ) -> bool {
        let bytes = self
            .num_subquantizers
            .checked_mul(self.codebook_size)
            .and_then(|value| value.checked_mul(self.k))
            .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()));
        let Some(bytes) = bytes else {
            return false;
        };
        if bytes > self.lookup_table_bytes {
            return false;
        }

        let Some(centers) = centers_pq.as_slice() else {
            return false;
        };
        let Some(codewords) = self.codewords.as_slice() else {
            return false;
        };
        let lookup_rows = self.num_subquantizers * self.codebook_size;
        lookup_tables.resize(lookup_rows * self.k, 0.0);
        let kernel = DistanceKernel::for_subdim(self.subdim);
        lookup_tables
            .par_chunks_mut(self.k * LOOKUP_BUILD_ROW_CHUNK)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let first_lookup_row = chunk_idx * LOOKUP_BUILD_ROW_CHUNK;
                for (local_row, target) in chunk.chunks_mut(self.k).enumerate() {
                    let lookup_row = first_lookup_row + local_row;
                    let subspace = lookup_row / self.codebook_size;
                    let query_code = lookup_row % self.codebook_size;
                    let codeword_offset =
                        (subspace * self.codebook_size + query_code) * self.subdim;
                    let codeword = &codewords[codeword_offset..codeword_offset + self.subdim];
                    for cluster in 0..self.k {
                        let center_offset = cluster * self.dim + subspace * self.subdim;
                        let center = &centers[center_offset..center_offset + self.subdim];
                        target[cluster] = kernel.distance(codeword, center);
                    }
                }
            });
        true
    }

    fn assign_adc_into(
        &self,
        codes: ArrayView2<'_, u8>,
        centers_pq: ArrayView2<'_, f32>,
        packed_pq4: Option<&PackedPq4Codes>,
        assignment: &mut AssignmentBuffers,
    ) -> Result<()> {
        let code_slice = codes
            .as_slice()
            .ok_or_else(|| invalid_argument("code matrix must be C-contiguous"))?;
        let center_slice = centers_pq
            .as_slice()
            .ok_or_else(|| invalid_argument("dense centers must be C-contiguous"))?;
        assignment.ensure_len(codes.nrows());
        if self.build_dense_lookup_tables_into(centers_pq, &mut assignment.lookup_tables) {
            if let Some(packed) = packed_pq4 {
                if pq4_fastscan_enabled() {
                    if assign_pq4_lookup_quantized_reusing_into(
                        packed,
                        &assignment.lookup_tables,
                        self.k,
                        &mut assignment.pq4_quantized_lookup_tables,
                        &mut assignment.labels,
                        &mut assignment.distances,
                    )
                    .is_none()
                    {
                        assign_pq4_lookup_into(
                            packed,
                            &assignment.lookup_tables,
                            self.k,
                            &mut assignment.labels,
                            &mut assignment.distances,
                        );
                    }
                } else {
                    assign_pq4_lookup_into(
                        packed,
                        &assignment.lookup_tables,
                        self.k,
                        &mut assignment.labels,
                        &mut assignment.distances,
                    );
                }
            } else {
                assign_with_lookup_into(
                    code_slice,
                    &assignment.lookup_tables,
                    codes.nrows(),
                    self.num_subquantizers,
                    self.codebook_size,
                    self.k,
                    &mut assignment.labels,
                    &mut assignment.distances,
                );
            }
            Ok(())
        } else {
            let codewords = self
                .codewords
                .as_slice()
                .ok_or_else(|| invalid_argument("codewords are not contiguous"))?;
            assign_adc_direct_into(
                code_slice,
                center_slice,
                codewords,
                codes.nrows(),
                self.num_subquantizers,
                self.codebook_size,
                self.subdim,
                self.k,
                &mut assignment.labels,
                &mut assignment.distances,
            );
            Ok(())
        }
    }

    fn assign_hybrid_into(
        &self,
        codes: ArrayView2<'_, u8>,
        vectors: ArrayView2<'_, f32>,
        centers_raw: ArrayView2<'_, f32>,
        refine_exact_top_l: usize,
        packed_pq4: Option<&PackedPq4Codes>,
        pdx_vectors: Option<&PdxMatrix>,
        assignment: &mut AssignmentBuffers,
    ) -> Result<()> {
        let code_slice = codes
            .as_slice()
            .ok_or_else(|| invalid_argument("code matrix must be C-contiguous"))?;
        let vector_slice = vectors
            .as_slice()
            .ok_or_else(|| invalid_argument("input vectors must be C-contiguous"))?;
        let centers_raw_slice = centers_raw
            .as_slice()
            .ok_or_else(|| invalid_argument("dense centers must be C-contiguous"))?;
        assignment.ensure_len(codes.nrows());
        let top_l = refine_exact_top_l.min(self.k);
        if top_l >= self.k {
            if let Some(pdx) = pdx_vectors {
                if pdx.rows() != vectors.nrows() || pdx.dim() != self.dim {
                    return Err(invalid_argument(
                        "PDX exact assignment matrix does not match input vectors",
                    ));
                }
                if pdx_pruning_enabled() {
                    pdx.assign_l2_pruned_into(
                        centers_raw_slice,
                        self.k,
                        &mut assignment.labels,
                        &mut assignment.distances,
                    )?;
                } else {
                    pdx.assign_l2_into(
                        centers_raw_slice,
                        self.k,
                        &mut assignment.labels,
                        &mut assignment.distances,
                    )?;
                }
            } else if flash_exact_enabled() {
                assign_l2_flash_into(
                    vector_slice,
                    centers_raw_slice,
                    vectors.nrows(),
                    self.dim,
                    self.k,
                    &mut assignment.labels,
                    &mut assignment.distances,
                )?;
            } else {
                assign_exact_dense_into(
                    vector_slice,
                    centers_raw_slice,
                    vectors.nrows(),
                    self.dim,
                    self.k,
                    &mut assignment.labels,
                    &mut assignment.distances,
                );
            }
            return Ok(());
        }

        if assignment.centers_pq.nrows() != self.k || assignment.centers_pq.ncols() != self.dim {
            assignment.centers_pq = Array2::<f32>::zeros((self.k, self.dim));
        }
        self.centers_to_pq_space_reusing(centers_raw, assignment.centers_pq.view_mut())?;
        if self.build_dense_lookup_tables_into(
            assignment.centers_pq.view(),
            &mut assignment.lookup_tables,
        ) {
            if let Some(packed) = packed_pq4 {
                if pq4_fastscan_enabled() {
                    if assignment.pq4_quantized_lookup_tables.update_from_f32(
                        &assignment.lookup_tables,
                        self.num_subquantizers,
                        self.k,
                    ) {
                        assign_hybrid_pq4_quantized_with_lookup_into(
                            packed,
                            &assignment.pq4_quantized_lookup_tables,
                            vector_slice,
                            centers_raw_slice,
                            codes.nrows(),
                            self.dim,
                            self.k,
                            top_l,
                            &mut assignment.labels,
                            &mut assignment.distances,
                        );
                        Ok(())
                    } else {
                        assign_hybrid_pq4_with_lookup_into(
                            packed,
                            vector_slice,
                            centers_raw_slice,
                            &assignment.lookup_tables,
                            codes.nrows(),
                            self.num_subquantizers,
                            self.dim,
                            self.k,
                            top_l,
                            &mut assignment.labels,
                            &mut assignment.distances,
                        );
                        Ok(())
                    }
                } else {
                    assign_hybrid_pq4_with_lookup_into(
                        packed,
                        vector_slice,
                        centers_raw_slice,
                        &assignment.lookup_tables,
                        codes.nrows(),
                        self.num_subquantizers,
                        self.dim,
                        self.k,
                        top_l,
                        &mut assignment.labels,
                        &mut assignment.distances,
                    );
                    Ok(())
                }
            } else {
                assign_hybrid_with_lookup_into(
                    code_slice,
                    vector_slice,
                    centers_raw_slice,
                    &assignment.lookup_tables,
                    codes.nrows(),
                    self.num_subquantizers,
                    self.codebook_size,
                    self.dim,
                    self.k,
                    top_l,
                    &mut assignment.labels,
                    &mut assignment.distances,
                );
                Ok(())
            }
        } else {
            let centers_pq_slice = assignment
                .centers_pq
                .as_slice()
                .ok_or_else(|| invalid_argument("dense centers must be C-contiguous"))?;
            let codewords = self
                .codewords
                .as_slice()
                .ok_or_else(|| invalid_argument("codewords are not contiguous"))?;
            assign_hybrid_direct_adc_into(
                code_slice,
                vector_slice,
                centers_raw_slice,
                centers_pq_slice,
                codewords,
                codes.nrows(),
                self.num_subquantizers,
                self.codebook_size,
                self.subdim,
                self.dim,
                self.k,
                top_l,
                &mut assignment.labels,
                &mut assignment.distances,
            );
            Ok(())
        }
    }

    fn update_dense_centers_from_codes(
        &self,
        codes: &[u8],
        rows: usize,
        labels: &[usize],
        distances: &[f32],
        centers: &mut Array2<f32>,
        bucket_scratch: &mut LabelBucketBuffers,
    ) -> Result<()> {
        let codewords = self
            .codewords
            .as_slice()
            .ok_or_else(|| invalid_argument("codewords are not contiguous"))?;
        let buckets = bucket_scratch.build(labels, self.k);
        let centers_slice = centers
            .as_slice_mut()
            .ok_or_else(|| invalid_argument("dense centers must be C-contiguous"))?;
        centers_slice
            .par_chunks_mut(self.dim)
            .enumerate()
            .for_each(|(cluster, center)| {
                mean_dense_center_from_codes_into(
                    codes,
                    buckets.rows_for(cluster),
                    codewords,
                    self.num_subquantizers,
                    self.codebook_size,
                    self.subdim,
                    center,
                );
            });

        let empty_clusters: Vec<usize> = buckets
            .sizes
            .iter()
            .enumerate()
            .filter_map(|(cluster, &size)| (size == 0).then_some(cluster))
            .collect();
        let farthest_points = select_farthest_rows(distances, empty_clusters.len());
        for (cluster, row_idx) in empty_clusters.into_iter().zip(farthest_points.into_iter()) {
            let code_row = row_slice(codes, row_idx.min(rows - 1), self.num_subquantizers);
            decode_code_to_pq_slice(
                code_row,
                &mut centers_slice[cluster * self.dim..(cluster + 1) * self.dim],
                codewords,
                self.num_subquantizers,
                self.codebook_size,
                self.subdim,
            );
        }

        Ok(())
    }

    fn update_dense_centers_from_vectors(
        &self,
        vectors: ArrayView2<'_, f32>,
        labels: &[usize],
        distances: &[f32],
        centers: &mut Array2<f32>,
        bucket_scratch: &mut LabelBucketBuffers,
    ) -> Result<()> {
        let vector_slice = vectors
            .as_slice()
            .ok_or_else(|| invalid_argument("input vectors must be C-contiguous"))?;
        let buckets = bucket_scratch.build(labels, self.k);
        let centers_slice = centers
            .as_slice_mut()
            .ok_or_else(|| invalid_argument("dense centers must be C-contiguous"))?;
        centers_slice
            .par_chunks_mut(self.dim)
            .enumerate()
            .for_each(|(cluster, center)| {
                mean_dense_center_from_vectors_into(
                    vector_slice,
                    buckets.rows_for(cluster),
                    self.dim,
                    center,
                );
            });

        let empty_clusters: Vec<usize> = buckets
            .sizes
            .iter()
            .enumerate()
            .filter_map(|(cluster, &size)| (size == 0).then_some(cluster))
            .collect();
        let farthest_points = select_farthest_rows(distances, empty_clusters.len());
        for (cluster, row_idx) in empty_clusters.into_iter().zip(farthest_points.into_iter()) {
            let source_offset = row_idx * self.dim;
            centers_slice[cluster * self.dim..(cluster + 1) * self.dim]
                .copy_from_slice(&vector_slice[source_offset..source_offset + self.dim]);
        }

        Ok(())
    }
}

pub(crate) fn compute_codeword_distances(codewords: ArrayView3<'_, f32>) -> Vec<f32> {
    let m = codewords.shape()[0];
    let ks = codewords.shape()[1];
    let ds = codewords.shape()[2];
    let mut output = vec![0f32; m * ks * ks];

    output
        .par_chunks_mut(ks * ks)
        .enumerate()
        .for_each(|(subspace, output_chunk)| {
            for left in 0..ks {
                for right in 0..ks {
                    let mut distance = 0.0;
                    for dim in 0..ds {
                        let diff =
                            codewords[[subspace, left, dim]] - codewords[[subspace, right, dim]];
                        distance += diff * diff;
                    }
                    output_chunk[left * ks + right] = distance;
                }
            }
        });

    output
}

#[cfg(test)]
fn compute_codeword_distances_scalar(codewords: ArrayView3<'_, f32>) -> Vec<f32> {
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

#[derive(Debug, Default)]
struct LabelBucketBuffers {
    sizes: Vec<usize>,
    offsets: Vec<usize>,
    cursors: Vec<usize>,
    rows: Vec<usize>,
}

impl LabelBucketBuffers {
    fn new() -> Self {
        Self::default()
    }

    fn build<'a>(&'a mut self, labels: &[usize], k: usize) -> LabelBuckets<'a> {
        self.sizes.resize(k, 0);
        self.sizes.fill(0);
        for &label in labels {
            self.sizes[label] += 1;
        }

        self.offsets.resize(k + 1, 0);
        for cluster in 0..k {
            self.offsets[cluster + 1] = self.offsets[cluster] + self.sizes[cluster];
        }

        self.cursors.resize(k, 0);
        self.cursors.copy_from_slice(&self.offsets[..k]);
        self.rows.resize(labels.len(), 0);
        for (row_idx, &label) in labels.iter().enumerate() {
            let cursor = &mut self.cursors[label];
            self.rows[*cursor] = row_idx;
            *cursor += 1;
        }

        LabelBuckets {
            sizes: &self.sizes,
            offsets: &self.offsets,
            rows: &self.rows,
        }
    }
}

struct LabelBuckets<'a> {
    sizes: &'a [usize],
    offsets: &'a [usize],
    rows: &'a [usize],
}

impl LabelBuckets<'_> {
    #[inline]
    fn rows_for(&self, cluster: usize) -> &[usize] {
        &self.rows[self.offsets[cluster]..self.offsets[cluster + 1]]
    }
}

fn normalize_dense_rows_in_place(values: &mut [f32], dim: usize) {
    debug_assert!(dim > 0);
    values.par_chunks_mut(dim).for_each(|row| {
        let norm_sq = row.iter().map(|value| value * value).sum::<f32>();
        if norm_sq <= f32::EPSILON {
            return;
        }
        let inv_norm = norm_sq.sqrt().recip();
        for value in row {
            *value *= inv_norm;
        }
    });
}

fn mean_dense_center_from_vectors_into(
    vectors: &[f32],
    rows: &[usize],
    dim: usize,
    center: &mut [f32],
) {
    if rows.is_empty() {
        return;
    }

    if rows.len() >= DENSE_CENTER_PAR_MIN_ROWS {
        let partial = rows
            .par_chunks(DENSE_CENTER_PAR_CHUNK_ROWS)
            .map(|chunk| {
                let mut partial = vec![0f32; dim];
                for &row_idx in chunk {
                    let row = &vectors[row_idx * dim..(row_idx + 1) * dim];
                    add_assign(&mut partial, row);
                }
                partial
            })
            .reduce_with(|mut left, right| {
                add_assign(&mut left, &right);
                left
            })
            .unwrap_or_else(|| vec![0f32; dim]);
        center.copy_from_slice(&partial);
    } else {
        center.fill(0.0);
        for &row_idx in rows {
            let row = &vectors[row_idx * dim..(row_idx + 1) * dim];
            add_assign(center, row);
        }
    }

    let scale = 1.0 / rows.len() as f32;
    for value in center.iter_mut() {
        *value *= scale;
    }
}

fn mean_dense_center_from_codes_into(
    codes: &[u8],
    rows: &[usize],
    codewords: &[f32],
    num_subquantizers: usize,
    codebook_size: usize,
    subdim: usize,
    center: &mut [f32],
) {
    let dim = num_subquantizers * subdim;
    if rows.is_empty() {
        return;
    }

    if rows.len() >= DENSE_CENTER_PAR_MIN_ROWS {
        let partial = rows
            .par_chunks(DENSE_CENTER_PAR_CHUNK_ROWS)
            .map(|chunk| {
                let mut partial = vec![0f32; dim];
                accumulate_code_rows_into_center(
                    codes,
                    chunk,
                    codewords,
                    num_subquantizers,
                    codebook_size,
                    subdim,
                    &mut partial,
                );
                partial
            })
            .reduce_with(|mut left, right| {
                add_assign(&mut left, &right);
                left
            })
            .unwrap_or_else(|| vec![0f32; dim]);
        center.copy_from_slice(&partial);
    } else {
        center.fill(0.0);
        accumulate_code_rows_into_center(
            codes,
            rows,
            codewords,
            num_subquantizers,
            codebook_size,
            subdim,
            center,
        );
    }

    let scale = 1.0 / rows.len() as f32;
    for value in center.iter_mut() {
        *value *= scale;
    }
}

fn accumulate_code_rows_into_center(
    codes: &[u8],
    rows: &[usize],
    codewords: &[f32],
    num_subquantizers: usize,
    codebook_size: usize,
    subdim: usize,
    center: &mut [f32],
) {
    for &row_idx in rows {
        let code_row = row_slice(codes, row_idx, num_subquantizers);
        for subspace in 0..num_subquantizers {
            let code = code_row[subspace] as usize;
            let source_offset = (subspace * codebook_size + code) * subdim;
            let target_offset = subspace * subdim;
            add_assign(
                &mut center[target_offset..target_offset + subdim],
                &codewords[source_offset..source_offset + subdim],
            );
        }
    }
}

fn row_slice<'a>(codes: &'a [u8], row_idx: usize, width: usize) -> &'a [u8] {
    let start = row_idx * width;
    let end = start + width;
    &codes[start..end]
}

fn decode_code_to_pq_slice(
    code_row: &[u8],
    target: &mut [f32],
    codewords: &[f32],
    num_subquantizers: usize,
    codebook_size: usize,
    subdim: usize,
) {
    for subspace in 0..num_subquantizers {
        let code = code_row[subspace] as usize;
        let source_offset = (subspace * codebook_size + code) * subdim;
        let target_offset = subspace * subdim;
        target[target_offset..target_offset + subdim]
            .copy_from_slice(&codewords[source_offset..source_offset + subdim]);
    }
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
    distances
        .iter()
        .enumerate()
        .rev()
        .find_map(|(row_idx, &distance)| {
            (distance.is_finite() && distance > 0.0).then_some(row_idx)
        })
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

fn assign_with_lookup_into(
    codes: &[u8],
    lookup_tables: &[f32],
    rows: usize,
    num_subquantizers: usize,
    codebook_size: usize,
    k: usize,
    labels: &mut [usize],
    distances: &mut [f32],
) {
    debug_assert_eq!(labels.len(), rows);
    debug_assert_eq!(distances.len(), rows);
    labels
        .par_chunks_mut(ASSIGN_CHUNK_ROWS)
        .zip(distances.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .enumerate()
        .for_each(|(chunk_idx, (label_chunk, distance_chunk))| {
            let row_start = chunk_idx * ASSIGN_CHUNK_ROWS;
            for lane in 0..label_chunk.len() {
                let code_row = row_slice(codes, row_start + lane, num_subquantizers);
                let (best_label, best_distance) =
                    select_lookup_min(code_row, lookup_tables, codebook_size, k);
                label_chunk[lane] = best_label;
                distance_chunk[lane] = best_distance;
            }
        });
}

fn assign_direct_into(
    codes: &[u8],
    centers: &[u8],
    codeword_distances: &[f32],
    rows: usize,
    num_subquantizers: usize,
    codebook_size: usize,
    k: usize,
    labels: &mut [usize],
    distances: &mut [f32],
) {
    debug_assert_eq!(labels.len(), rows);
    debug_assert_eq!(distances.len(), rows);
    labels
        .par_chunks_mut(ASSIGN_CHUNK_ROWS)
        .zip(distances.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .enumerate()
        .for_each(|(chunk_idx, (label_chunk, distance_chunk))| {
            let row_start = chunk_idx * ASSIGN_CHUNK_ROWS;
            for lane in 0..label_chunk.len() {
                let code_row = row_slice(codes, row_start + lane, num_subquantizers);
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

                label_chunk[lane] = best_cluster;
                distance_chunk[lane] = best_distance;
            }
        });
}

fn assign_adc_direct_into(
    codes: &[u8],
    centers_pq: &[f32],
    codewords: &[f32],
    rows: usize,
    num_subquantizers: usize,
    codebook_size: usize,
    subdim: usize,
    k: usize,
    labels: &mut [usize],
    distances: &mut [f32],
) {
    debug_assert_eq!(labels.len(), rows);
    debug_assert_eq!(distances.len(), rows);
    let dim = num_subquantizers * subdim;
    let kernel = DistanceKernel::for_subdim(subdim);
    labels
        .par_chunks_mut(ASSIGN_CHUNK_ROWS)
        .zip(distances.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .enumerate()
        .for_each(|(chunk_idx, (label_chunk, distance_chunk))| {
            let row_start = chunk_idx * ASSIGN_CHUNK_ROWS;
            for lane in 0..label_chunk.len() {
                let code_row = row_slice(codes, row_start + lane, num_subquantizers);
                let mut best_cluster = 0usize;
                let mut best_distance = f32::INFINITY;
                for cluster in 0..k {
                    let mut total = 0.0;
                    for subspace in 0..num_subquantizers {
                        let codeword_offset =
                            (subspace * codebook_size + code_row[subspace] as usize) * subdim;
                        let center_offset = cluster * dim + subspace * subdim;
                        total += kernel.distance(
                            &codewords[codeword_offset..codeword_offset + subdim],
                            &centers_pq[center_offset..center_offset + subdim],
                        );
                    }
                    if total < best_distance {
                        best_distance = total;
                        best_cluster = cluster;
                    }
                }
                label_chunk[lane] = best_cluster;
                distance_chunk[lane] = best_distance;
            }
        });
}

#[derive(Clone, Copy, Debug)]
struct ClusterCandidate {
    cluster: usize,
    distance: f32,
}

struct Pq4HybridBlockScratch {
    candidates: Vec<ClusterCandidate>,
    candidate_lens: [usize; crate::pq4::PQ4_BLOCK_ROWS],
    scores: [u16; crate::pq4::PQ4_BLOCK_ROWS],
}

impl Pq4HybridBlockScratch {
    fn new(top_l: usize) -> Self {
        Self {
            candidates: vec![
                ClusterCandidate {
                    cluster: 0,
                    distance: f32::INFINITY,
                };
                crate::pq4::PQ4_BLOCK_ROWS * top_l
            ],
            candidate_lens: [0usize; crate::pq4::PQ4_BLOCK_ROWS],
            scores: [0u16; crate::pq4::PQ4_BLOCK_ROWS],
        }
    }

    fn reset(&mut self, rows: usize) {
        self.candidate_lens[..rows].fill(0);
    }
}

fn candidate_is_better(left: ClusterCandidate, right: ClusterCandidate) -> bool {
    left.distance < right.distance
        || (left.distance == right.distance && left.cluster < right.cluster)
}

fn push_top_candidate(
    candidates: &mut Vec<ClusterCandidate>,
    limit: usize,
    candidate: ClusterCandidate,
) {
    if candidates.len() < limit {
        candidates.push(candidate);
        return;
    }

    let mut worst_idx = 0usize;
    for idx in 1..candidates.len() {
        let current = candidates[idx];
        let worst = candidates[worst_idx];
        if current.distance > worst.distance
            || (current.distance == worst.distance && current.cluster > worst.cluster)
        {
            worst_idx = idx;
        }
    }

    if candidate_is_better(candidate, candidates[worst_idx]) {
        candidates[worst_idx] = candidate;
    }
}

fn push_top_candidate_slot(
    candidates: &mut [ClusterCandidate],
    len: &mut usize,
    candidate: ClusterCandidate,
) {
    if *len < candidates.len() {
        candidates[*len] = candidate;
        *len += 1;
        return;
    }

    let mut worst_idx = 0usize;
    for idx in 1..*len {
        let current = candidates[idx];
        let worst = candidates[worst_idx];
        if current.distance > worst.distance
            || (current.distance == worst.distance && current.cluster > worst.cluster)
        {
            worst_idx = idx;
        }
    }

    if candidate_is_better(candidate, candidates[worst_idx]) {
        candidates[worst_idx] = candidate;
    }
}

fn sort_candidates(candidates: &mut [ClusterCandidate]) {
    candidates.sort_unstable_by(|left, right| {
        left.distance
            .total_cmp(&right.distance)
            .then_with(|| left.cluster.cmp(&right.cluster))
    });
}

fn top_l_lookup_candidates(
    code_row: &[u8],
    lookup_tables: &[f32],
    codebook_size: usize,
    k: usize,
    top_l: usize,
    candidates: &mut Vec<ClusterCandidate>,
) {
    candidates.clear();
    for cluster in 0..k {
        let mut distance = lookup_tables[(code_row[0] as usize) * k + cluster];
        for subspace in 1..code_row.len() {
            let row_offset = (subspace * codebook_size + code_row[subspace] as usize) * k;
            distance += lookup_tables[row_offset + cluster];
        }
        push_top_candidate(candidates, top_l, ClusterCandidate { cluster, distance });
    }
    sort_candidates(candidates);
}

fn top_l_pq4_lookup_candidates(
    packed: &PackedPq4Codes,
    row_idx: usize,
    lookup_tables: &[f32],
    num_subquantizers: usize,
    k: usize,
    top_l: usize,
    candidates: &mut Vec<ClusterCandidate>,
) {
    candidates.clear();
    let block = row_idx / crate::pq4::PQ4_BLOCK_ROWS;
    let lane = row_idx % crate::pq4::PQ4_BLOCK_ROWS;
    for cluster in 0..k {
        let mut distance = 0.0f32;
        for pair in 0..packed.pair_count() {
            let byte = packed.byte(block, pair, lane);
            let left_subspace = pair * 2;
            let left_code = (byte & 0x0f) as usize;
            distance += lookup_tables[(left_subspace * 16 + left_code) * k + cluster];

            let right_subspace = left_subspace + 1;
            if right_subspace < num_subquantizers {
                let right_code = (byte >> 4) as usize;
                distance += lookup_tables[(right_subspace * 16 + right_code) * k + cluster];
            }
        }
        push_top_candidate(candidates, top_l, ClusterCandidate { cluster, distance });
    }
    sort_candidates(candidates);
}

fn top_l_adc_candidates_direct(
    code_row: &[u8],
    centers_pq: &[f32],
    codewords: &[f32],
    num_subquantizers: usize,
    codebook_size: usize,
    subdim: usize,
    dim: usize,
    k: usize,
    top_l: usize,
    kernel: DistanceKernel,
    candidates: &mut Vec<ClusterCandidate>,
) {
    candidates.clear();
    for cluster in 0..k {
        let mut distance = 0.0;
        for subspace in 0..num_subquantizers {
            let codeword_offset = (subspace * codebook_size + code_row[subspace] as usize) * subdim;
            let center_offset = cluster * dim + subspace * subdim;
            distance += kernel.distance(
                &codewords[codeword_offset..codeword_offset + subdim],
                &centers_pq[center_offset..center_offset + subdim],
            );
        }
        push_top_candidate(candidates, top_l, ClusterCandidate { cluster, distance });
    }
    sort_candidates(candidates);
}

fn assign_hybrid_with_lookup_into(
    codes: &[u8],
    vectors: &[f32],
    centers_raw: &[f32],
    lookup_tables: &[f32],
    rows: usize,
    num_subquantizers: usize,
    codebook_size: usize,
    dim: usize,
    k: usize,
    top_l: usize,
    labels: &mut [usize],
    distances: &mut [f32],
) {
    debug_assert_eq!(labels.len(), rows);
    debug_assert_eq!(distances.len(), rows);
    let kernel = DistanceKernel::for_subdim(dim);
    labels
        .par_chunks_mut(ASSIGN_CHUNK_ROWS)
        .zip(distances.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .enumerate()
        .for_each_init(
            || Vec::with_capacity(top_l),
            |candidates, (chunk_idx, (label_chunk, distance_chunk))| {
                let row_start = chunk_idx * ASSIGN_CHUNK_ROWS;
                for lane in 0..label_chunk.len() {
                    let row = row_start + lane;
                    let code_row = row_slice(codes, row, num_subquantizers);
                    let vector_row = &vectors[row * dim..(row + 1) * dim];
                    top_l_lookup_candidates(
                        code_row,
                        lookup_tables,
                        codebook_size,
                        k,
                        top_l,
                        candidates,
                    );
                    let (best_label, best_distance) =
                        best_exact_candidate(vector_row, centers_raw, dim, candidates, kernel);
                    label_chunk[lane] = best_label;
                    distance_chunk[lane] = best_distance;
                }
            },
        );
}

#[cfg(test)]
fn assign_hybrid_pq4_with_lookup(
    packed: &PackedPq4Codes,
    vectors: &[f32],
    centers_raw: &[f32],
    lookup_tables: &[f32],
    rows: usize,
    num_subquantizers: usize,
    dim: usize,
    k: usize,
    top_l: usize,
) -> (Vec<usize>, Vec<f32>) {
    let mut labels = vec![0usize; rows];
    let mut distances = vec![0.0f32; rows];
    assign_hybrid_pq4_with_lookup_into(
        packed,
        vectors,
        centers_raw,
        lookup_tables,
        rows,
        num_subquantizers,
        dim,
        k,
        top_l,
        &mut labels,
        &mut distances,
    );
    (labels, distances)
}

fn assign_hybrid_pq4_with_lookup_into(
    packed: &PackedPq4Codes,
    vectors: &[f32],
    centers_raw: &[f32],
    lookup_tables: &[f32],
    rows: usize,
    num_subquantizers: usize,
    dim: usize,
    k: usize,
    top_l: usize,
    labels: &mut [usize],
    distances: &mut [f32],
) {
    debug_assert_eq!(labels.len(), rows);
    debug_assert_eq!(distances.len(), rows);
    let kernel = DistanceKernel::for_subdim(dim);
    labels
        .par_chunks_mut(ASSIGN_CHUNK_ROWS)
        .zip(distances.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .enumerate()
        .for_each_init(
            || Vec::with_capacity(top_l),
            |candidates, (chunk_idx, (label_chunk, distance_chunk))| {
                let row_start = chunk_idx * ASSIGN_CHUNK_ROWS;
                for lane in 0..label_chunk.len() {
                    let row_idx = row_start + lane;
                    let vector_row = &vectors[row_idx * dim..(row_idx + 1) * dim];
                    top_l_pq4_lookup_candidates(
                        packed,
                        row_idx,
                        lookup_tables,
                        num_subquantizers,
                        k,
                        top_l,
                        candidates,
                    );
                    let (best_label, best_distance) =
                        best_exact_candidate(vector_row, centers_raw, dim, candidates, kernel);
                    label_chunk[lane] = best_label;
                    distance_chunk[lane] = best_distance;
                }
            },
        );
}

#[cfg(test)]
fn assign_hybrid_pq4_quantized_with_lookup(
    packed: &PackedPq4Codes,
    quantized: &QuantizedPq4LookupTables,
    vectors: &[f32],
    centers_raw: &[f32],
    rows: usize,
    dim: usize,
    k: usize,
    top_l: usize,
) -> (Vec<usize>, Vec<f32>) {
    let mut labels = vec![0usize; rows];
    let mut distances = vec![0.0f32; rows];
    assign_hybrid_pq4_quantized_with_lookup_into(
        packed,
        quantized,
        vectors,
        centers_raw,
        rows,
        dim,
        k,
        top_l,
        &mut labels,
        &mut distances,
    );
    (labels, distances)
}

fn assign_hybrid_pq4_quantized_with_lookup_into(
    packed: &PackedPq4Codes,
    quantized: &QuantizedPq4LookupTables,
    vectors: &[f32],
    centers_raw: &[f32],
    rows: usize,
    dim: usize,
    k: usize,
    top_l: usize,
    labels: &mut [usize],
    distances: &mut [f32],
) {
    debug_assert_eq!(labels.len(), rows);
    debug_assert_eq!(distances.len(), rows);
    let kernel = DistanceKernel::for_subdim(dim);
    let scan_cluster = selected_pq4_scan_cluster();
    labels
        .par_chunks_mut(ASSIGN_CHUNK_ROWS)
        .zip(distances.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .enumerate()
        .for_each_init(
            || Pq4HybridBlockScratch::new(top_l),
            |scratch, (task_idx, (label_task, distance_task))| {
                let first_block = task_idx * (ASSIGN_CHUNK_ROWS / crate::pq4::PQ4_BLOCK_ROWS);
                for local_block in 0..label_task.len().div_ceil(crate::pq4::PQ4_BLOCK_ROWS) {
                    let block = first_block + local_block;
                    let lane_start = local_block * crate::pq4::PQ4_BLOCK_ROWS;
                    let lane_stop = (lane_start + crate::pq4::PQ4_BLOCK_ROWS).min(label_task.len());
                    let label_block = &mut label_task[lane_start..lane_stop];
                    let distance_block = &mut distance_task[lane_start..lane_stop];
                    scratch.reset(label_block.len());

                    for cluster in 0..k {
                        unsafe {
                            scan_cluster(packed, quantized, block, cluster, &mut scratch.scores);
                        }
                        for lane in 0..label_block.len() {
                            let start = lane * top_l;
                            let stop = start + top_l;
                            let distance = quantized
                                .approximate_distance_for_cluster(cluster, scratch.scores[lane]);
                            push_top_candidate_slot(
                                &mut scratch.candidates[start..stop],
                                &mut scratch.candidate_lens[lane],
                                ClusterCandidate { cluster, distance },
                            );
                        }
                    }

                    for lane in 0..label_block.len() {
                        let start = lane * top_l;
                        let stop = start + scratch.candidate_lens[lane];
                        sort_candidates(&mut scratch.candidates[start..stop]);
                        let row = block * crate::pq4::PQ4_BLOCK_ROWS + lane;
                        let vector_row = &vectors[row * dim..(row + 1) * dim];
                        let (best_label, best_distance) = best_exact_candidate(
                            vector_row,
                            centers_raw,
                            dim,
                            &scratch.candidates[start..stop],
                            kernel,
                        );
                        label_block[lane] = best_label;
                        distance_block[lane] = best_distance;
                    }
                }
            },
        );
}

fn assign_hybrid_direct_adc_into(
    codes: &[u8],
    vectors: &[f32],
    centers_raw: &[f32],
    centers_pq: &[f32],
    codewords: &[f32],
    rows: usize,
    num_subquantizers: usize,
    codebook_size: usize,
    subdim: usize,
    dim: usize,
    k: usize,
    top_l: usize,
    labels: &mut [usize],
    distances: &mut [f32],
) {
    debug_assert_eq!(labels.len(), rows);
    debug_assert_eq!(distances.len(), rows);
    let kernel = DistanceKernel::for_subdim(dim);
    let adc_kernel = DistanceKernel::for_subdim(subdim);
    labels
        .par_chunks_mut(ASSIGN_CHUNK_ROWS)
        .zip(distances.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .enumerate()
        .for_each_init(
            || Vec::with_capacity(top_l),
            |candidates, (chunk_idx, (label_chunk, distance_chunk))| {
                let row_start = chunk_idx * ASSIGN_CHUNK_ROWS;
                for lane in 0..label_chunk.len() {
                    let row = row_start + lane;
                    let code_row = row_slice(codes, row, num_subquantizers);
                    let vector_row = &vectors[row * dim..(row + 1) * dim];
                    top_l_adc_candidates_direct(
                        code_row,
                        centers_pq,
                        codewords,
                        num_subquantizers,
                        codebook_size,
                        subdim,
                        dim,
                        k,
                        top_l,
                        adc_kernel,
                        candidates,
                    );
                    let (best_label, best_distance) =
                        best_exact_candidate(vector_row, centers_raw, dim, candidates, kernel);
                    label_chunk[lane] = best_label;
                    distance_chunk[lane] = best_distance;
                }
            },
        );
}

fn assign_exact_dense_into(
    vectors: &[f32],
    centers_raw: &[f32],
    rows: usize,
    dim: usize,
    k: usize,
    labels: &mut [usize],
    distances: &mut [f32],
) {
    debug_assert_eq!(labels.len(), rows);
    debug_assert_eq!(distances.len(), rows);
    labels
        .par_chunks_mut(ASSIGN_CHUNK_ROWS)
        .zip(distances.par_chunks_mut(ASSIGN_CHUNK_ROWS))
        .enumerate()
        .for_each(|(chunk_idx, (label_chunk, distance_chunk))| {
            let row_start = chunk_idx * ASSIGN_CHUNK_ROWS;
            for lane in 0..label_chunk.len() {
                let row = row_start + lane;
                let vector_row = &vectors[row * dim..(row + 1) * dim];
                let (best_cluster, best_distance) =
                    nearest_l2_center_any(vector_row, centers_raw, k, dim);
                label_chunk[lane] = best_cluster;
                distance_chunk[lane] = best_distance;
            }
        });
}

fn best_exact_candidate(
    vector_row: &[f32],
    centers_raw: &[f32],
    dim: usize,
    candidates: &[ClusterCandidate],
    kernel: DistanceKernel,
) -> (usize, f32) {
    let mut best_cluster = 0usize;
    let mut best_distance = f32::INFINITY;
    for candidate in candidates {
        let center = &centers_raw[candidate.cluster * dim..(candidate.cluster + 1) * dim];
        let distance = kernel.distance(vector_row, center);
        if distance < best_distance
            || (distance == best_distance && candidate.cluster < best_cluster)
        {
            best_distance = distance;
            best_cluster = candidate.cluster;
        }
    }
    (best_cluster, best_distance)
}

#[cfg(test)]
mod tests {
    use super::{
        assign_exact_dense_into, assign_hybrid_pq4_quantized_with_lookup,
        assign_hybrid_pq4_with_lookup, compute_codeword_distances,
        compute_codeword_distances_scalar, select_farthest_rows,
    };
    use crate::pdx::PdxMatrix;
    use crate::pq4::{PackedPq4Codes, QuantizedPq4LookupTables};
    use ndarray::Array3;

    #[test]
    fn select_farthest_rows_matches_descending_order() {
        let distances = [0.5, 9.0, 4.0, 9.0, 3.5, 8.25];
        assert_eq!(select_farthest_rows(&distances, 0), Vec::<usize>::new());
        assert_eq!(select_farthest_rows(&distances, 1), vec![1]);
        assert_eq!(select_farthest_rows(&distances, 3), vec![1, 3, 5]);
        assert_eq!(select_farthest_rows(&distances, 10), vec![1, 3, 5, 2, 4, 0]);
    }

    #[test]
    fn parallel_codeword_distances_match_scalar_reference() {
        let codewords = Array3::from_shape_fn((4, 7, 5), |(subspace, code, dim)| {
            ((subspace * 17 + code * 11 + dim * 5) % 31) as f32 / 7.0
        });
        assert_eq!(
            compute_codeword_distances(codewords.view()),
            compute_codeword_distances_scalar(codewords.view())
        );
    }

    #[test]
    fn pdx_exact_assignment_matches_dense_assignment_path() {
        let rows = 73;
        let dim = 13;
        let k = 9;
        let vectors: Vec<f32> = (0..rows * dim)
            .map(|idx| ((idx * 17 + 5) % 113) as f32 / 37.0)
            .collect();
        let centers: Vec<f32> = (0..k * dim)
            .map(|idx| ((idx * 19 + 7) % 107) as f32 / 31.0)
            .collect();

        let mut dense_labels = vec![0usize; rows];
        let mut dense_distances = vec![0.0f32; rows];
        assign_exact_dense_into(
            &vectors,
            &centers,
            rows,
            dim,
            k,
            &mut dense_labels,
            &mut dense_distances,
        );

        let pdx = PdxMatrix::from_row_major(&vectors, rows, dim).unwrap();
        let mut pdx_labels = vec![0usize; rows];
        let mut pdx_distances = vec![0.0f32; rows];
        pdx.assign_l2_into(&centers, k, &mut pdx_labels, &mut pdx_distances)
            .unwrap();

        assert_eq!(pdx_labels, dense_labels);
        for (left, right) in pdx_distances.iter().zip(dense_distances.iter()) {
            assert!((left - right).abs() < 1.0e-5);
        }
    }

    #[test]
    fn quantized_pq4_hybrid_shortlist_matches_exact_for_u8_lut_values() {
        let rows = 41;
        let num_subquantizers = 5;
        let dim = 10;
        let k = 7;
        let top_l = 3;
        let codes: Vec<u8> = (0..rows * num_subquantizers)
            .map(|idx| ((idx * 7 + 2) % 16) as u8)
            .collect();
        let vectors: Vec<f32> = (0..rows * dim)
            .map(|idx| ((idx * 13 + 5) % 101) as f32 / 31.0)
            .collect();
        let centers: Vec<f32> = (0..k * dim)
            .map(|idx| ((idx * 11 + 3) % 89) as f32 / 29.0)
            .collect();
        let lookup_tables: Vec<f32> = (0..num_subquantizers * 16 * k)
            .map(|idx| (idx % 256) as f32)
            .collect();
        let packed = PackedPq4Codes::pack(&codes, rows, num_subquantizers).unwrap();
        let quantized =
            QuantizedPq4LookupTables::from_f32(&lookup_tables, num_subquantizers, k).unwrap();

        assert_eq!(
            assign_hybrid_pq4_quantized_with_lookup(
                &packed, &quantized, &vectors, &centers, rows, dim, k, top_l,
            ),
            assign_hybrid_pq4_with_lookup(
                &packed,
                &vectors,
                &centers,
                &lookup_tables,
                rows,
                num_subquantizers,
                dim,
                k,
                top_l,
            )
        );
    }
}
