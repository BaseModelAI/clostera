use ndarray::{Array2, Array3, ArrayView2};
use rand::SeedableRng;
use rand::seq::index;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::error::{Result, invalid_argument};
use crate::pqkmeans::{PqKMeans, compute_codeword_distances, distance_index};

const EPSILON: f64 = 1.0e-12;
const AUTOK_ASSIGN_CHUNK_ROWS: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoKMethod {
    Bic,
    DaviesBouldin,
    CentroidSilhouette,
    Elbow,
}

impl AutoKMethod {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "bic" => Ok(Self::Bic),
            "davies_bouldin" => Ok(Self::DaviesBouldin),
            "centroid_silhouette" => Ok(Self::CentroidSilhouette),
            "elbow" => Ok(Self::Elbow),
            _ => Err(invalid_argument(format!(
                "unsupported auto_k_method '{name}'; expected one of bic, davies_bouldin, centroid_silhouette, elbow"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bic => "bic",
            Self::DaviesBouldin => "davies_bouldin",
            Self::CentroidSilhouette => "centroid_silhouette",
            Self::Elbow => "elbow",
        }
    }

    pub fn variants() -> [&'static str; 4] {
        ["bic", "davies_bouldin", "centroid_silhouette", "elbow"]
    }
}

#[derive(Clone, Debug)]
pub struct AutoKAnalysis {
    pub candidate_ks: Vec<usize>,
    pub inertia: Vec<f64>,
    pub bic: Vec<f64>,
    pub davies_bouldin: Vec<f64>,
    pub centroid_silhouette: Vec<f64>,
    pub elbow: Vec<f64>,
    pub min_cluster_size: Vec<usize>,
    pub max_cluster_size: Vec<usize>,
    pub sample_size: usize,
}

impl AutoKAnalysis {
    pub fn select(&self, method: AutoKMethod) -> Result<AutoKSelection> {
        if self.candidate_ks.is_empty() {
            return Err(invalid_argument("candidate_ks must not be empty"));
        }

        let index = match method {
            AutoKMethod::Bic => argmax_finite(&self.bic),
            AutoKMethod::DaviesBouldin => argmin_finite(&self.davies_bouldin),
            AutoKMethod::CentroidSilhouette => argmax_finite(&self.centroid_silhouette),
            AutoKMethod::Elbow => argmax_finite(&self.elbow),
        }
        .unwrap_or_else(|| argmin_finite(&self.inertia).unwrap_or(0));

        Ok(AutoKSelection {
            method,
            index,
            k: self.candidate_ks[index],
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AutoKSelection {
    pub method: AutoKMethod,
    pub index: usize,
    pub k: usize,
}

pub fn analyze_k_candidates(
    codewords: Array3<f32>,
    codes: ArrayView2<'_, u8>,
    candidate_ks: &[usize],
    iterations: usize,
    seed: u64,
    verbose: bool,
    lookup_table_bytes: usize,
    sample_rows: usize,
) -> Result<AutoKAnalysis> {
    if iterations == 0 {
        return Err(invalid_argument("iterations must be greater than zero"));
    }
    if codes.nrows() == 0 {
        return Err(invalid_argument("codes must contain at least one row"));
    }

    let sampled_codes = sample_code_rows(codes, sample_rows, seed)?;
    let candidate_ks = normalize_candidate_ks(candidate_ks, sampled_codes.nrows())?;
    let sample_size = sampled_codes.nrows();
    let codeword_distances =
        std::sync::Arc::<[f32]>::from(compute_codeword_distances(codewords.view()));

    struct CandidateMetrics {
        offset: usize,
        inertia: f64,
        bic: f64,
        davies_bouldin: f64,
        centroid_silhouette: f64,
        min_cluster_size: usize,
        max_cluster_size: usize,
    }

    let mut metrics = candidate_ks
        .par_iter()
        .enumerate()
        .map(|(offset, &k)| -> Result<CandidateMetrics> {
            let mut clusterer = PqKMeans::with_codeword_distances(
                codewords.clone(),
                std::sync::Arc::clone(&codeword_distances),
                None,
                k,
                iterations,
                seed.wrapping_add(offset as u64),
                verbose,
                lookup_table_bytes,
            )?;
            clusterer.fit(sampled_codes.view())?;

            let centers = clusterer.cluster_centers()?.to_owned();
            let summary = summarize_assignments(
                sampled_codes.view(),
                centers.view(),
                &codeword_distances,
                codewords.dim().0,
                codewords.dim().1,
            )?;
            let sizes = cluster_sizes(&summary.labels, k);

            let total_sse = summary
                .best_distances
                .iter()
                .map(|&value| value as f64)
                .sum::<f64>();
            Ok(CandidateMetrics {
                offset,
                inertia: total_sse / sample_size as f64,
                bic: compute_bic(
                    total_sse,
                    sample_size,
                    k,
                    codewords.dim().0 * codewords.dim().2,
                ),
                davies_bouldin: compute_davies_bouldin(
                    centers.view(),
                    &summary.labels,
                    &sizes,
                    &summary.best_distances,
                    &codeword_distances,
                    codewords.dim().0,
                    codewords.dim().1,
                ),
                centroid_silhouette: compute_centroid_silhouette(
                    &summary.best_distances,
                    &summary.second_best_distances,
                ),
                min_cluster_size: sizes.iter().copied().min().unwrap_or(0),
                max_cluster_size: sizes.iter().copied().max().unwrap_or(0),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    metrics.sort_unstable_by_key(|row| row.offset);

    let inertia: Vec<f64> = metrics.iter().map(|row| row.inertia).collect();
    let bic: Vec<f64> = metrics.iter().map(|row| row.bic).collect();
    let davies_bouldin: Vec<f64> = metrics.iter().map(|row| row.davies_bouldin).collect();
    let centroid_silhouette: Vec<f64> = metrics.iter().map(|row| row.centroid_silhouette).collect();
    let min_cluster_size: Vec<usize> = metrics.iter().map(|row| row.min_cluster_size).collect();
    let max_cluster_size: Vec<usize> = metrics.iter().map(|row| row.max_cluster_size).collect();

    let elbow = compute_elbow_scores(&candidate_ks, &inertia);

    Ok(AutoKAnalysis {
        candidate_ks,
        inertia,
        bic,
        davies_bouldin,
        centroid_silhouette,
        elbow,
        min_cluster_size,
        max_cluster_size,
        sample_size,
    })
}

fn normalize_candidate_ks(candidate_ks: &[usize], max_k: usize) -> Result<Vec<usize>> {
    let mut normalized: Vec<usize> = candidate_ks
        .iter()
        .copied()
        .filter(|&k| k > 0 && k <= max_k)
        .collect();
    normalized.sort_unstable();
    normalized.dedup();
    if normalized.is_empty() {
        return Err(invalid_argument(
            "candidate_ks must contain at least one value between 1 and the sampled row count",
        ));
    }
    Ok(normalized)
}

fn sample_code_rows(
    codes: ArrayView2<'_, u8>,
    sample_rows: usize,
    seed: u64,
) -> Result<Array2<u8>> {
    if sample_rows == 0 || codes.nrows() <= sample_rows {
        return Ok(codes.to_owned());
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA57A_7E3D_A11C_0DE5);
    let mut indices = index::sample(&mut rng, codes.nrows(), sample_rows).into_vec();
    indices.sort_unstable();

    let mut sampled = Array2::<u8>::zeros((sample_rows, codes.ncols()));
    for (out_row, row_idx) in indices.into_iter().enumerate() {
        sampled.row_mut(out_row).assign(&codes.row(row_idx));
    }
    Ok(sampled)
}

struct AssignmentSummary {
    labels: Vec<usize>,
    best_distances: Vec<f32>,
    second_best_distances: Vec<f32>,
}

fn summarize_assignments(
    codes: ArrayView2<'_, u8>,
    centers: ndarray::ArrayView2<'_, u8>,
    codeword_distances: &[f32],
    num_subquantizers: usize,
    codebook_size: usize,
) -> Result<AssignmentSummary> {
    let code_slice = codes
        .as_slice()
        .ok_or_else(|| invalid_argument("code matrix must be C-contiguous"))?;
    let center_slice = centers
        .as_slice()
        .ok_or_else(|| invalid_argument("cluster centers must be C-contiguous"))?;
    let k = centers.nrows();
    let lookup_tables = build_center_lookup_tables(
        center_slice,
        codeword_distances,
        num_subquantizers,
        codebook_size,
        k,
    );

    let mut labels = vec![0usize; codes.nrows()];
    let mut best_distances = vec![0.0f32; codes.nrows()];
    let mut second_best_distances = vec![0.0f32; codes.nrows()];
    labels
        .par_chunks_mut(AUTOK_ASSIGN_CHUNK_ROWS)
        .zip(best_distances.par_chunks_mut(AUTOK_ASSIGN_CHUNK_ROWS))
        .zip(second_best_distances.par_chunks_mut(AUTOK_ASSIGN_CHUNK_ROWS))
        .enumerate()
        .for_each_init(
            || vec![0.0f32; k],
            |buffer, (chunk_idx, ((label_chunk, best_chunk), second_chunk))| {
                let row_start = chunk_idx * AUTOK_ASSIGN_CHUNK_ROWS;
                for lane in 0..label_chunk.len() {
                    let row_idx = row_start + lane;
                    let code_row =
                        &code_slice[row_idx * num_subquantizers..(row_idx + 1) * num_subquantizers];
                    let first_offset = (code_row[0] as usize) * k;
                    buffer.copy_from_slice(&lookup_tables[first_offset..first_offset + k]);
                    for subspace in 1..num_subquantizers {
                        let row_offset =
                            (subspace * codebook_size + code_row[subspace] as usize) * k;
                        for cluster in 0..k {
                            buffer[cluster] += lookup_tables[row_offset + cluster];
                        }
                    }

                    let (best_label, best_value, second_value) = best_two(buffer);
                    label_chunk[lane] = best_label;
                    best_chunk[lane] = best_value;
                    second_chunk[lane] = second_value;
                }
            },
        );

    Ok(AssignmentSummary {
        labels,
        best_distances,
        second_best_distances,
    })
}

fn build_center_lookup_tables(
    centers: &[u8],
    codeword_distances: &[f32],
    num_subquantizers: usize,
    codebook_size: usize,
    k: usize,
) -> Vec<f32> {
    let mut lookup_tables = vec![0.0f32; num_subquantizers * codebook_size * k];
    for subspace in 0..num_subquantizers {
        for query_code in 0..codebook_size {
            let target_offset = (subspace * codebook_size + query_code) * k;
            for cluster in 0..k {
                let center_code = centers[cluster * num_subquantizers + subspace] as usize;
                lookup_tables[target_offset + cluster] = codeword_distances
                    [distance_index(subspace, query_code, center_code, codebook_size)];
            }
        }
    }
    lookup_tables
}

fn best_two(values: &[f32]) -> (usize, f32, f32) {
    let mut best_index = 0usize;
    let mut best_value = f32::INFINITY;
    let mut second_value = f32::INFINITY;
    for (index, &value) in values.iter().enumerate() {
        if value < best_value {
            second_value = best_value;
            best_value = value;
            best_index = index;
        } else if value < second_value {
            second_value = value;
        }
    }
    (best_index, best_value, second_value)
}

fn cluster_sizes(labels: &[usize], k: usize) -> Vec<usize> {
    let mut sizes = vec![0usize; k];
    for &label in labels {
        sizes[label] += 1;
    }
    sizes
}

fn compute_bic(total_sse: f64, sample_size: usize, k: usize, effective_dim: usize) -> f64 {
    let n = sample_size as f64;
    let d = effective_dim as f64;
    let residual_dof = ((sample_size.saturating_sub(k)).max(1) * effective_dim) as f64;
    let variance = (total_sse / residual_dof).max(EPSILON);
    let log_likelihood =
        -0.5 * n * d * (2.0 * std::f64::consts::PI * variance).ln() - 0.5 * total_sse / variance;
    let parameters = (k * (effective_dim + 1)) as f64;
    log_likelihood - 0.5 * parameters * n.max(2.0).ln()
}

fn compute_davies_bouldin(
    centers: ndarray::ArrayView2<'_, u8>,
    labels: &[usize],
    cluster_sizes: &[usize],
    best_distances: &[f32],
    codeword_distances: &[f32],
    num_subquantizers: usize,
    codebook_size: usize,
) -> f64 {
    if centers.nrows() < 2 {
        return f64::NAN;
    }

    let mut scatters = vec![0.0f64; centers.nrows()];
    let mut counts = vec![0usize; centers.nrows()];
    for (&cluster, &distance) in labels.iter().zip(best_distances.iter()) {
        scatters[cluster] += distance as f64;
        counts[cluster] += 1;
    }

    for cluster in 0..centers.nrows() {
        if counts[cluster] > 0 {
            scatters[cluster] = (scatters[cluster] / counts[cluster] as f64).sqrt();
        }
    }

    let center_slice = centers.as_slice().expect("centers are contiguous");
    let mut total = 0.0f64;
    let mut active_clusters = 0usize;
    for left in 0..centers.nrows() {
        if cluster_sizes[left] == 0 {
            continue;
        }
        active_clusters += 1;
        let mut worst = 0.0f64;
        for right in 0..centers.nrows() {
            if left == right || cluster_sizes[right] == 0 {
                continue;
            }
            let mut distance = 0.0f64;
            for subspace in 0..num_subquantizers {
                let left_code = center_slice[left * num_subquantizers + subspace] as usize;
                let right_code = center_slice[right * num_subquantizers + subspace] as usize;
                distance += codeword_distances
                    [distance_index(subspace, left_code, right_code, codebook_size)]
                    as f64;
            }
            let separation = distance.sqrt().max(EPSILON);
            worst = worst.max((scatters[left] + scatters[right]) / separation);
        }
        total += worst;
    }

    if active_clusters == 0 {
        f64::NAN
    } else {
        total / active_clusters as f64
    }
}

fn compute_centroid_silhouette(best_distances: &[f32], second_best_distances: &[f32]) -> f64 {
    if best_distances.is_empty() {
        return f64::NAN;
    }

    best_distances
        .iter()
        .zip(second_best_distances.iter())
        .map(|(&best, &second)| {
            let a = (best as f64).sqrt();
            let b = (second as f64).sqrt();
            if !a.is_finite() || !b.is_finite() {
                return 0.0;
            }
            let denom = a.max(b).max(EPSILON);
            (b - a) / denom
        })
        .sum::<f64>()
        / best_distances.len() as f64
}

fn compute_elbow_scores(candidate_ks: &[usize], inertia: &[f64]) -> Vec<f64> {
    if candidate_ks.len() < 3 {
        return vec![0.0; candidate_ks.len()];
    }

    let x_values: Vec<f64> = candidate_ks.iter().map(|&k| (k as f64).ln()).collect();
    let y_values: Vec<f64> = inertia
        .iter()
        .map(|&value| value.max(EPSILON).ln())
        .collect();
    let x_min = *x_values.first().unwrap_or(&0.0);
    let x_max = *x_values.last().unwrap_or(&1.0);
    let y_min = y_values.iter().copied().fold(f64::INFINITY, f64::min);
    let y_max = y_values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let x_span = (x_max - x_min).max(EPSILON);
    let y_span = (y_max - y_min).max(EPSILON);

    x_values
        .iter()
        .zip(y_values.iter())
        .enumerate()
        .map(|(index, (&x, &y))| {
            if index == 0 || index + 1 == candidate_ks.len() {
                return 0.0;
            }
            let x_norm = (x - x_min) / x_span;
            let y_norm = (y - y_min) / y_span;
            (1.0 - x_norm - y_norm).max(0.0)
        })
        .collect()
}

fn argmax_finite(values: &[f64]) -> Option<usize> {
    values
        .iter()
        .enumerate()
        .filter(|(_, value)| value.is_finite())
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(index, _)| index)
}

fn argmin_finite(values: &[f64]) -> Option<usize> {
    values
        .iter()
        .enumerate()
        .filter(|(_, value)| value.is_finite())
        .min_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(index, _)| index)
}

#[cfg(test)]
mod tests {
    use super::{AutoKMethod, compute_elbow_scores};

    #[test]
    fn elbow_prefers_middle_of_bending_curve() {
        let ks = vec![4, 8, 16, 32, 64];
        let inertia = vec![100.0, 54.0, 31.0, 24.0, 20.0];
        let scores = compute_elbow_scores(&ks, &inertia);
        let best_index = scores
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| left.total_cmp(right))
            .map(|(index, _)| index)
            .unwrap();
        assert_eq!(best_index, 2);
    }

    #[test]
    fn method_names_round_trip() {
        for name in AutoKMethod::variants() {
            assert_eq!(AutoKMethod::parse(name).unwrap().as_str(), name);
        }
    }
}
