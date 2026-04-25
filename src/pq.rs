use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use ndarray::{Array2, Array3, ArrayView2, s};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::error::{Result, invalid_argument};
use crate::math::{
    apply_rotation, apply_rotation_into, identity, orthogonal_procrustes, pca_quantile_indices,
    recommended_batch_rows, rotation_batch_mib,
};
use crate::simd::DistanceKernel;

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

fn select_farthest_indices(distances: &[f32], count: usize) -> Vec<usize> {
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

const ROTATION_BATCH_MIB: usize = 32;

#[derive(Clone, Debug)]
pub struct ProductQuantizer {
    num_subquantizers: usize,
    codebook_size: usize,
    iterations: usize,
    seed: u64,
    opq_iterations: usize,
    codewords: Option<Array3<f32>>,
    subdim: Option<usize>,
    rotation: Option<Array2<f32>>,
}

impl ProductQuantizer {
    pub fn new(
        num_subquantizers: usize,
        codebook_size: usize,
        iterations: usize,
        seed: u64,
        opq_iterations: usize,
    ) -> Result<Self> {
        if num_subquantizers == 0 {
            return Err(invalid_argument(
                "num_subquantizers must be greater than zero",
            ));
        }
        if !(2..=256).contains(&codebook_size) {
            return Err(invalid_argument("codebook_size must be in [2, 256]"));
        }
        if iterations == 0 {
            return Err(invalid_argument("iterations must be greater than zero"));
        }

        Ok(Self {
            num_subquantizers,
            codebook_size,
            iterations,
            seed,
            opq_iterations,
            codewords: None,
            subdim: None,
            rotation: None,
        })
    }

    pub fn from_codewords(
        codewords: Array3<f32>,
        rotation: Option<Array2<f32>>,
        iterations: usize,
        seed: u64,
        opq_iterations: usize,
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
                    "rotation must be square and match the original dimensionality",
                ));
            }
        }

        Ok(Self {
            num_subquantizers: m,
            codebook_size: ks,
            iterations,
            seed,
            opq_iterations,
            codewords: Some(codewords),
            subdim: Some(ds),
            rotation,
        })
    }

    pub fn fit(&mut self, data: ArrayView2<'_, f32>) -> Result<()> {
        if data.nrows() <= self.codebook_size {
            return Err(invalid_argument(
                "training data must contain more rows than the codebook size",
            ));
        }
        if data.ncols() % self.num_subquantizers != 0 {
            return Err(invalid_argument(
                "input dimensionality must be divisible by num_subquantizers",
            ));
        }

        let subdim = data.ncols() / self.num_subquantizers;
        let (codewords, rotation) = if self.opq_iterations > 0 {
            let rotation = self.fit_opq_rotation(data)?;
            let rotated = apply_rotation(data, rotation.view())?;
            (self.fit_codewords(rotated.view())?, Some(rotation))
        } else {
            (self.fit_codewords(data)?, None)
        };

        self.subdim = Some(subdim);
        self.codewords = Some(codewords);
        self.rotation = rotation;
        Ok(())
    }

    pub fn encode(&self, data: ArrayView2<'_, f32>) -> Result<Array2<u8>> {
        let codewords = self.codewords()?;
        let subdim = self.subdim()?;
        if data.ncols() != self.num_subquantizers * subdim {
            return Err(invalid_argument(
                "input dimensionality does not match trained codewords",
            ));
        }

        match self.rotation() {
            None => self.encode_matrix(data, codewords.view()),
            Some(rotation) => self.encode_rotated(data, codewords.view(), rotation.view()),
        }
    }

    pub fn decode(&self, codes: ArrayView2<'_, u8>) -> Result<Array2<f32>> {
        let codewords = self.codewords()?;
        if codes.ncols() != self.num_subquantizers {
            return Err(invalid_argument(
                "code dimensionality does not match trained codewords",
            ));
        }
        let decoded_rotated = self.decode_matrix(codes, codewords.view())?;
        match self.rotation() {
            None => Ok(decoded_rotated),
            Some(rotation) => apply_rotation(decoded_rotated.view(), rotation.t()),
        }
    }

    pub fn codewords(&self) -> Result<&Array3<f32>> {
        self.codewords
            .as_ref()
            .ok_or_else(|| invalid_argument("product quantizer has not been fitted"))
    }

    pub fn num_subquantizers(&self) -> usize {
        self.num_subquantizers
    }

    pub fn codebook_size(&self) -> usize {
        self.codebook_size
    }

    pub fn iterations(&self) -> usize {
        self.iterations
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn opq_iterations(&self) -> usize {
        self.opq_iterations
    }

    pub fn subdim(&self) -> Result<usize> {
        self.subdim
            .ok_or_else(|| invalid_argument("product quantizer has not been fitted"))
    }

    pub fn rotation(&self) -> Option<&Array2<f32>> {
        self.rotation.as_ref()
    }

    fn fit_codewords(&self, data: ArrayView2<'_, f32>) -> Result<Array3<f32>> {
        let subdim = data.ncols() / self.num_subquantizers;
        let centers_per_subspace: Vec<Array2<f32>> = (0..self.num_subquantizers)
            .into_par_iter()
            .map(|subspace| {
                let start = subspace * subdim;
                let stop = start + subdim;
                let chunk = data.slice(s![.., start..stop]);
                self.fit_subspace_kmeans(chunk, self.seed.wrapping_add(subspace as u64))
            })
            .collect::<Result<Vec<_>>>()?;

        let mut codewords =
            Array3::<f32>::zeros((self.num_subquantizers, self.codebook_size, subdim));
        for (subspace, centers) in centers_per_subspace.into_iter().enumerate() {
            codewords.slice_mut(s![subspace, .., ..]).assign(&centers);
        }

        Ok(codewords)
    }

    fn fit_opq_rotation(&self, data: ArrayView2<'_, f32>) -> Result<Array2<f32>> {
        let mut rotation = identity(data.ncols());
        let mut rotated = data.to_owned();

        for _ in 0..self.opq_iterations {
            let codewords = self.fit_codewords(rotated.view())?;
            let codes = self.encode_matrix(rotated.view(), codewords.view())?;
            let reconstructed = self.decode_matrix(codes.view(), codewords.view())?;
            rotation = orthogonal_procrustes(data, reconstructed.view())?;
            rotated = apply_rotation(data, rotation.view())?;
        }

        Ok(rotation)
    }

    fn fit_subspace_kmeans(&self, data: ArrayView2<'_, f32>, seed: u64) -> Result<Array2<f32>> {
        let mut centers = self.initialize_subspace_centers(data, seed)?;
        let mut assignments = vec![0usize; data.nrows()];
        let mut errors = vec![0f32; data.nrows()];
        let kernel = DistanceKernel::for_subdim(data.ncols());
        let row_width = data.ncols();

        for _ in 0..self.iterations {
            let centers_slice = centers
                .as_slice()
                .ok_or_else(|| invalid_argument("center matrix must be C-contiguous"))?;
            assignments
                .par_iter_mut()
                .zip(errors.par_iter_mut())
                .enumerate()
                .for_each(|(row_idx, (assignment, error))| {
                    let row = data.row(row_idx);
                    let subvector = row.as_slice().expect("subspace rows are contiguous");
                    let mut best_center = 0usize;
                    let mut best_distance = f32::INFINITY;
                    for center_idx in 0..self.codebook_size {
                        let start = center_idx * row_width;
                        let stop = start + row_width;
                        let centroid = &centers_slice[start..stop];
                        let distance = kernel.distance(subvector, centroid);
                        if distance < best_distance {
                            best_distance = distance;
                            best_center = center_idx;
                        }
                    }
                    *assignment = best_center;
                    *error = best_distance;
                });

            let (sums, counts) = assignments
                .par_iter()
                .enumerate()
                .fold(
                    || {
                        (
                            Array2::<f32>::zeros((self.codebook_size, data.ncols())),
                            vec![0usize; self.codebook_size],
                        )
                    },
                    |(mut partial_sums, mut partial_counts), (row_idx, &cluster)| {
                        partial_counts[cluster] += 1;
                        {
                            let row = data.row(row_idx);
                            let mut target = partial_sums.row_mut(cluster);
                            target += &row;
                        }
                        (partial_sums, partial_counts)
                    },
                )
                .reduce(
                    || {
                        (
                            Array2::<f32>::zeros((self.codebook_size, data.ncols())),
                            vec![0usize; self.codebook_size],
                        )
                    },
                    |(mut left_sums, mut left_counts), (right_sums, right_counts)| {
                        left_sums += &right_sums;
                        for (left, right) in left_counts.iter_mut().zip(right_counts) {
                            *left += right;
                        }
                        (left_sums, left_counts)
                    },
                );

            let empty_count = counts.iter().filter(|&&count| count == 0).count();
            let farthest = select_farthest_indices(&errors, empty_count);
            let mut farthest_cursor = 0usize;

            for cluster in 0..self.codebook_size {
                if counts[cluster] == 0 {
                    let replacement = farthest[farthest_cursor];
                    farthest_cursor += 1;
                    centers.row_mut(cluster).assign(&data.row(replacement));
                    continue;
                }
                let averaged = &sums.row(cluster) / counts[cluster] as f32;
                centers.row_mut(cluster).assign(&averaged);
            }
        }

        Ok(centers)
    }

    fn initialize_subspace_centers(
        &self,
        data: ArrayView2<'_, f32>,
        seed: u64,
    ) -> Result<Array2<f32>> {
        let selected =
            pca_quantile_indices(data, self.codebook_size).or_else(|_| -> Result<Vec<usize>> {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                let mut indices: Vec<usize> = (0..data.nrows()).collect();
                indices.shuffle(&mut rng);
                Ok(indices.into_iter().take(self.codebook_size).collect())
            })?;

        let mut centers = Array2::<f32>::zeros((self.codebook_size, data.ncols()));
        for (center_idx, row_idx) in selected.into_iter().enumerate() {
            centers.row_mut(center_idx).assign(&data.row(row_idx));
        }
        Ok(centers)
    }

    fn encode_rotated(
        &self,
        data: ArrayView2<'_, f32>,
        codewords: ndarray::ArrayView3<'_, f32>,
        rotation: ArrayView2<'_, f32>,
    ) -> Result<Array2<u8>> {
        let batch_rows =
            recommended_batch_rows(data.ncols(), rotation_batch_mib(ROTATION_BATCH_MIB));
        let mut output = Array2::<u8>::zeros((data.nrows(), self.num_subquantizers));
        let mut rotated_buffer = Array2::<f32>::zeros((batch_rows, data.ncols()));

        for start in (0..data.nrows()).step_by(batch_rows) {
            let end = (start + batch_rows).min(data.nrows());
            let rows = end - start;
            let rotated = rotated_buffer.slice_mut(s![..rows, ..]);
            apply_rotation_into(data.slice(s![start..end, ..]), rotation, rotated)?;
            self.encode_matrix_into(
                rotated_buffer.slice(s![..rows, ..]),
                codewords,
                output.slice_mut(s![start..end, ..]),
            )?;
        }

        Ok(output)
    }

    fn encode_matrix(
        &self,
        data: ArrayView2<'_, f32>,
        codewords: ndarray::ArrayView3<'_, f32>,
    ) -> Result<Array2<u8>> {
        let mut output = Array2::<u8>::zeros((data.nrows(), self.num_subquantizers));
        self.encode_matrix_into(data, codewords, output.view_mut())?;
        Ok(output)
    }

    fn encode_matrix_into(
        &self,
        data: ArrayView2<'_, f32>,
        codewords: ndarray::ArrayView3<'_, f32>,
        output: ndarray::ArrayViewMut2<'_, u8>,
    ) -> Result<()> {
        let subdim = codewords.shape()[2];
        let data_slice = data
            .as_slice()
            .ok_or_else(|| invalid_argument("input matrix must be C-contiguous"))?;
        let codewords_slice = codewords
            .as_slice()
            .ok_or_else(|| invalid_argument("codewords are not contiguous"))?;
        let output_slice = output
            .into_slice()
            .ok_or_else(|| invalid_argument("output matrix must be C-contiguous"))?;
        let kernel = DistanceKernel::for_subdim(subdim);

        output_slice
            .par_chunks_mut(self.num_subquantizers)
            .enumerate()
            .for_each(|(row_idx, code_row)| {
                let row = &data_slice[row_idx * data.ncols()..(row_idx + 1) * data.ncols()];
                for subspace in 0..self.num_subquantizers {
                    let data_start = subspace * subdim;
                    let data_stop = data_start + subdim;
                    let subvector = &row[data_start..data_stop];

                    let mut best_code = 0usize;
                    let mut best_distance = f32::INFINITY;
                    for code in 0..self.codebook_size {
                        let code_offset = (subspace * self.codebook_size + code) * subdim;
                        let centroid = &codewords_slice[code_offset..code_offset + subdim];
                        let distance = kernel.distance(subvector, centroid);
                        if distance < best_distance {
                            best_distance = distance;
                            best_code = code;
                        }
                    }
                    code_row[subspace] = best_code as u8;
                }
            });

        Ok(())
    }

    fn decode_matrix(
        &self,
        codes: ArrayView2<'_, u8>,
        codewords: ndarray::ArrayView3<'_, f32>,
    ) -> Result<Array2<f32>> {
        let subdim = codewords.shape()[2];
        let codes_slice = codes
            .as_slice()
            .ok_or_else(|| invalid_argument("code matrix must be C-contiguous"))?;
        let codewords_slice = codewords
            .as_slice()
            .ok_or_else(|| invalid_argument("codewords are not contiguous"))?;

        let mut output = vec![0f32; codes.nrows() * self.num_subquantizers * subdim];
        output
            .par_chunks_mut(self.num_subquantizers * subdim)
            .enumerate()
            .for_each(|(row_idx, decoded_row)| {
                let code_row = &codes_slice
                    [row_idx * self.num_subquantizers..(row_idx + 1) * self.num_subquantizers];
                for subspace in 0..self.num_subquantizers {
                    let code = code_row[subspace] as usize;
                    let source_offset = (subspace * self.codebook_size + code) * subdim;
                    let target_offset = subspace * subdim;
                    decoded_row[target_offset..target_offset + subdim]
                        .copy_from_slice(&codewords_slice[source_offset..source_offset + subdim]);
                }
            });

        Ok(Array2::from_shape_vec(
            (codes.nrows(), self.num_subquantizers * subdim),
            output,
        )?)
    }
}
