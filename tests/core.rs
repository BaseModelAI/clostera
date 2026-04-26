use _clostera::{InitMethod, PqKMeans, ProductQuantizer};
use ndarray::{Array1, Array2, ArrayView2};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;

fn synthetic_vectors(
    seed: u64,
    clusters: usize,
    points_per_cluster: usize,
    dim: usize,
) -> (Array2<f32>, Vec<usize>) {
    let mut data = Vec::with_capacity(clusters * points_per_cluster * dim);
    let mut labels = Vec::with_capacity(clusters * points_per_cluster);

    for cluster in 0..clusters {
        for point in 0..points_per_cluster {
            for feature in 0..dim {
                let base = cluster as f32 * 4.0;
                let pattern = (((seed as usize + point * 13 + feature * 7 + cluster * 17) % 100)
                    as f32)
                    / 500.0;
                data.push(base + pattern + feature as f32 * 0.01);
            }
            labels.push(cluster);
        }
    }

    (
        Array2::from_shape_vec((clusters * points_per_cluster, dim), data).unwrap(),
        labels,
    )
}

#[test]
fn pq_encode_decode_is_deterministic() {
    let (vectors, _) = synthetic_vectors(7, 4, 48, 16);
    let mut encoder = ProductQuantizer::new(4, 16, 6, 7, 0).unwrap();
    encoder.fit(vectors.view()).unwrap();

    let codes_a = encoder.encode(vectors.view()).unwrap();
    let codes_b = encoder.encode(vectors.view()).unwrap();
    assert_eq!(codes_a, codes_b);

    let decoded = encoder.decode(codes_a.view()).unwrap();
    assert_eq!(decoded.dim(), vectors.dim());

    let mse = vectors
        .iter()
        .zip(decoded.iter())
        .map(|(lhs, rhs)| {
            let diff = lhs - rhs;
            diff * diff
        })
        .sum::<f32>()
        / vectors.len() as f32;
    assert!(
        mse < 0.15,
        "expected compact reconstruction error, got {mse}"
    );
}

#[test]
fn pq_weighted_fit_matches_unweighted_with_unit_weights() {
    let (vectors, _) = synthetic_vectors(9, 4, 40, 16);
    let weights = Array1::<f32>::ones(vectors.nrows());
    let mut unweighted = ProductQuantizer::new(4, 16, 5, 9, 0).unwrap();
    let mut weighted = ProductQuantizer::new(4, 16, 5, 9, 0).unwrap();

    unweighted.fit(vectors.view()).unwrap();
    weighted
        .fit_weighted(vectors.view(), weights.view())
        .unwrap();

    assert_eq!(
        unweighted.codewords().unwrap(),
        weighted.codewords().unwrap()
    );
    assert_eq!(
        unweighted.encode(vectors.view()).unwrap(),
        weighted.encode(vectors.view()).unwrap()
    );
}

#[test]
fn pqkmeans_recovers_cluster_structure() {
    let (vectors, truth) = synthetic_vectors(11, 4, 64, 24);
    let mut encoder = ProductQuantizer::new(6, 24, 8, 11, 0).unwrap();
    encoder.fit(vectors.view()).unwrap();
    let codes = encoder.encode(vectors.view()).unwrap();

    let mut clusterer = PqKMeans::new(
        encoder.codewords().unwrap().to_owned(),
        4,
        8,
        11,
        false,
        1 << 26,
    )
    .unwrap();
    clusterer.fit(codes.view()).unwrap();

    let labels = clusterer.labels();
    let purity = majority_purity(labels, &truth, 4);
    assert!(
        purity > 0.95,
        "expected strong cluster purity, got {purity}"
    );
    assert_eq!(clusterer.cluster_centers().unwrap().dim(), (4, 6));
}

#[test]
fn dense_adc_path_exposes_dense_and_encoded_centers() {
    let (vectors, truth) = synthetic_vectors(13, 4, 48, 24);
    let mut encoder = ProductQuantizer::new(6, 16, 6, 13, 0).unwrap();
    encoder.fit(vectors.view()).unwrap();
    let codes = encoder.encode(vectors.view()).unwrap();

    let mut clusterer = PqKMeans::new(
        encoder.codewords().unwrap().to_owned(),
        4,
        6,
        13,
        false,
        1 << 26,
    )
    .unwrap();
    clusterer.fit_adc(codes.view()).unwrap();

    assert_eq!(clusterer.cluster_centers().unwrap().dim(), (4, 6));
    assert_eq!(clusterer.dense_cluster_centers().unwrap().dim(), (4, 24));
    let labels = clusterer.predict_adc(codes.view()).unwrap();
    assert_eq!(labels, clusterer.labels());
    assert!(majority_purity(&labels, &truth, 4) > 0.95);
}

#[test]
fn hybrid_top_l_k_matches_bruteforce_dense_assignment_for_fixed_centers() {
    let (vectors, _) = synthetic_vectors(17, 4, 32, 16);
    let mut encoder = ProductQuantizer::new(4, 16, 6, 17, 0).unwrap();
    encoder.fit(vectors.view()).unwrap();
    let codes = encoder.encode(vectors.view()).unwrap();
    let centers = seeded_dense_centers(vectors.view(), 4, 32);

    let mut clusterer = PqKMeans::new(
        encoder.codewords().unwrap().to_owned(),
        4,
        6,
        17,
        false,
        1 << 26,
    )
    .unwrap();
    clusterer
        .set_dense_cluster_centers(centers.clone())
        .unwrap();

    let actual = clusterer
        .predict_hybrid(codes.view(), vectors.view(), 4)
        .unwrap();
    let expected = brute_force_dense_labels(vectors.view(), centers.view());
    assert_eq!(actual, expected);
}

#[test]
fn hybrid_top_l_one_matches_adc_top_one_for_fixed_centers() {
    let (vectors, _) = synthetic_vectors(23, 5, 32, 20);
    let mut encoder = ProductQuantizer::new(5, 16, 6, 23, 0).unwrap();
    encoder.fit(vectors.view()).unwrap();
    let codes = encoder.encode(vectors.view()).unwrap();
    let centers = seeded_dense_centers(vectors.view(), 5, 32);

    let mut clusterer = PqKMeans::new(
        encoder.codewords().unwrap().to_owned(),
        5,
        6,
        23,
        false,
        1 << 26,
    )
    .unwrap();
    clusterer.set_dense_cluster_centers(centers).unwrap();

    let adc = clusterer.predict_adc(codes.view()).unwrap();
    let hybrid = clusterer
        .predict_hybrid(codes.view(), vectors.view(), 1)
        .unwrap();
    assert_eq!(hybrid, adc);
}

#[test]
fn hybrid_pq4_packed_top_l_matches_direct_adc_shortlist() {
    let (vectors, _) = synthetic_vectors(37, 5, 40, 20);
    let mut encoder = ProductQuantizer::new(5, 16, 6, 37, 0).unwrap();
    encoder.fit(vectors.view()).unwrap();
    let codes = encoder.encode(vectors.view()).unwrap();
    let centers = seeded_dense_centers(vectors.view(), 5, 40);

    let mut packed_clusterer = PqKMeans::new(
        encoder.codewords().unwrap().to_owned(),
        5,
        6,
        37,
        false,
        1 << 26,
    )
    .unwrap();
    packed_clusterer
        .set_dense_cluster_centers(centers.clone())
        .unwrap();

    let mut direct_clusterer =
        PqKMeans::new(encoder.codewords().unwrap().to_owned(), 5, 6, 37, false, 0).unwrap();
    direct_clusterer.set_dense_cluster_centers(centers).unwrap();

    assert_eq!(
        packed_clusterer
            .predict_hybrid(codes.view(), vectors.view(), 2)
            .unwrap(),
        direct_clusterer
            .predict_hybrid(codes.view(), vectors.view(), 2)
            .unwrap()
    );
}

#[test]
fn spherical_hybrid_keeps_dense_centers_normalized() {
    let rows = 96;
    let dim = 16;
    let mut vectors = Array2::from_shape_fn((rows, dim), |(row, col)| {
        ((row * 17 + col * 11 + 5) % 101) as f32 / 23.0 + 0.01
    });
    for mut row in vectors.outer_iter_mut() {
        let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt();
        row.mapv_inplace(|value| value / norm);
    }

    let mut encoder = ProductQuantizer::new(4, 16, 5, 41, 0).unwrap();
    encoder.fit(vectors.view()).unwrap();
    let codes = encoder.encode(vectors.view()).unwrap();
    let mut clusterer = PqKMeans::new_with_options_and_spherical(
        encoder.codewords().unwrap().to_owned(),
        None,
        6,
        5,
        41,
        false,
        1 << 26,
        InitMethod::FarthestFirst,
        false,
        true,
    )
    .unwrap();
    clusterer
        .fit_hybrid(codes.view(), vectors.view(), 3)
        .unwrap();

    for center in clusterer.dense_cluster_centers().unwrap().outer_iter() {
        let norm = center.iter().map(|value| value * value).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1.0e-4, "center norm was {norm}");
    }
}

#[test]
fn pqkmeans_supports_configurable_initialization_methods() {
    let (vectors, _) = synthetic_vectors(29, 4, 32, 16);
    let mut encoder = ProductQuantizer::new(4, 16, 5, 29, 0).unwrap();
    encoder.fit(vectors.view()).unwrap();
    let codes = encoder.encode(vectors.view()).unwrap();

    for init_method in [
        InitMethod::FarthestFirst,
        InitMethod::KMeansPlusPlus,
        InitMethod::Random,
    ] {
        let mut clusterer = PqKMeans::new_with_options(
            encoder.codewords().unwrap().to_owned(),
            None,
            4,
            5,
            29,
            false,
            1 << 26,
            init_method,
            false,
        )
        .unwrap();
        clusterer.fit(codes.view()).unwrap();
        assert_eq!(clusterer.labels().len(), codes.nrows());
        assert_eq!(clusterer.cluster_centers().unwrap().dim(), (4, 4));
    }
}

#[test]
fn pqkmeans_conservative_early_stopping_shortens_stable_runs() {
    let codewords = ndarray::Array3::from_shape_vec(
        (2, 4, 1),
        vec![0.0, 10.0, 20.0, 30.0, 0.0, 10.0, 20.0, 30.0],
    )
    .unwrap();
    let mut code_data = Vec::new();
    for _ in 0..64 {
        code_data.extend_from_slice(&[0, 0]);
        code_data.extend_from_slice(&[3, 3]);
    }
    let codes = Array2::from_shape_vec((128, 2), code_data).unwrap();

    let mut clusterer = PqKMeans::new_with_options(
        codewords,
        None,
        2,
        20,
        31,
        false,
        1 << 20,
        InitMethod::FarthestFirst,
        true,
    )
    .unwrap();
    clusterer.fit(codes.view()).unwrap();

    assert!(clusterer.inertia_history().len() < 20);
    assert!(clusterer.inertia_history().len() >= 5);
}

fn majority_purity(predicted: &[usize], truth: &[usize], clusters: usize) -> f32 {
    let mut counts = vec![vec![0usize; clusters]; clusters];
    for (&predicted_label, &truth_label) in predicted.iter().zip(truth.iter()) {
        counts[predicted_label][truth_label] += 1;
    }
    let correct: usize = counts
        .into_iter()
        .map(|row| row.into_iter().max().unwrap_or(0))
        .sum();
    correct as f32 / truth.len() as f32
}

fn seeded_dense_centers(
    vectors: ArrayView2<'_, f32>,
    clusters: usize,
    points_per_cluster: usize,
) -> Array2<f32> {
    let mut centers = Array2::<f32>::zeros((clusters, vectors.ncols()));
    for cluster in 0..clusters {
        centers
            .row_mut(cluster)
            .assign(&vectors.row(cluster * points_per_cluster));
    }
    centers
}

fn brute_force_dense_labels(
    vectors: ArrayView2<'_, f32>,
    centers: ArrayView2<'_, f32>,
) -> Vec<usize> {
    vectors
        .outer_iter()
        .map(|row| {
            let mut best_cluster = 0usize;
            let mut best_distance = f32::INFINITY;
            for (cluster, center) in centers.outer_iter().enumerate() {
                let distance = row
                    .iter()
                    .zip(center.iter())
                    .map(|(left, right)| {
                        let diff = left - right;
                        diff * diff
                    })
                    .sum::<f32>();
                if distance < best_distance {
                    best_distance = distance;
                    best_cluster = cluster;
                }
            }
            best_cluster
        })
        .collect()
}

#[test]
fn optimized_pqkmeans_matches_scalar_reference() {
    let (vectors, _) = synthetic_vectors(19, 5, 48, 24);
    let mut encoder = ProductQuantizer::new(6, 16, 6, 19, 0).unwrap();
    encoder.fit(vectors.view()).unwrap();
    let codes = encoder.encode(vectors.view()).unwrap();

    let codewords = encoder.codewords().unwrap().to_owned();
    let reference = reference_pqkmeans_fit(codewords.view(), codes.view(), 5, 6, 19);

    let mut clusterer = PqKMeans::new(codewords, 5, 6, 19, false, 1 << 26).unwrap();
    clusterer.fit(codes.view()).unwrap();

    assert_eq!(clusterer.cluster_centers().unwrap(), &reference.centers);
    assert_eq!(clusterer.labels(), reference.labels.as_slice());
    for (actual, expected) in clusterer
        .inertia_history()
        .iter()
        .zip(reference.inertia_history.iter())
    {
        assert!((actual - expected).abs() < 1e-9);
    }
}

struct ReferenceFit {
    centers: Array2<u8>,
    labels: Vec<usize>,
    inertia_history: Vec<f64>,
}

fn reference_pqkmeans_fit(
    codewords: ndarray::ArrayView3<'_, f32>,
    codes: ndarray::ArrayView2<'_, u8>,
    k: usize,
    iterations: usize,
    seed: u64,
) -> ReferenceFit {
    let num_subquantizers = codewords.shape()[0];
    let codebook_size = codewords.shape()[1];
    let codeword_distances = reference_codeword_distances(codewords);
    let codes_slice = codes.as_slice().unwrap();
    let mut centers = reference_initialize_centers(
        codes_slice,
        codes.nrows(),
        num_subquantizers,
        codebook_size,
        k,
        seed,
        &codeword_distances,
    );
    let mut labels = Vec::new();
    let mut inertia_history = Vec::new();

    for iteration in 0..iterations {
        let (next_labels, distances) = reference_assign_codes(
            codes_slice,
            centers.as_slice().unwrap(),
            codes.nrows(),
            num_subquantizers,
            codebook_size,
            k,
            &codeword_distances,
        );
        let inertia = distances.iter().copied().map(f64::from).sum::<f64>() / codes.nrows() as f64;
        labels = next_labels;
        inertia_history.push(inertia);
        if iteration + 1 != iterations {
            centers = reference_update_centers(
                codes_slice,
                &labels,
                &distances,
                centers.view(),
                num_subquantizers,
                codebook_size,
                k,
                &codeword_distances,
            );
        }
    }

    ReferenceFit {
        centers,
        labels,
        inertia_history,
    }
}

fn reference_initialize_centers(
    codes: &[u8],
    rows: usize,
    width: usize,
    codebook_size: usize,
    k: usize,
    seed: u64,
    codeword_distances: &[f32],
) -> Array2<u8> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut candidate_indices: Vec<usize> = (0..rows).collect();
    candidate_indices.shuffle(&mut rng);

    let first = candidate_indices[0];
    let mut selected = vec![first];
    let mut selected_mask = vec![false; rows];
    selected_mask[first] = true;
    let mut min_distances = vec![f32::INFINITY; rows];

    reference_update_min_distances(
        codes,
        reference_row_slice(codes, first, width),
        &mut min_distances,
        width,
        codebook_size,
        codeword_distances,
    );
    for _ in 1..k {
        let next = min_distances
            .iter()
            .enumerate()
            .filter(|(row_idx, _)| !selected_mask[*row_idx])
            .max_by(|(_, left), (_, right)| {
                left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(row_idx, _)| row_idx)
            .unwrap();
        selected.push(next);
        selected_mask[next] = true;
        reference_update_min_distances(
            codes,
            reference_row_slice(codes, next, width),
            &mut min_distances,
            width,
            codebook_size,
            codeword_distances,
        );
    }

    let mut centers = Array2::<u8>::zeros((k, width));
    for (center_idx, row_idx) in selected.into_iter().enumerate() {
        centers
            .row_mut(center_idx)
            .assign(&ndarray::ArrayView1::from(reference_row_slice(
                codes, row_idx, width,
            )));
    }
    centers
}

fn reference_update_min_distances(
    codes: &[u8],
    center: &[u8],
    min_distances: &mut [f32],
    width: usize,
    codebook_size: usize,
    codeword_distances: &[f32],
) {
    for (row_idx, best_distance) in min_distances.iter_mut().enumerate() {
        let code = reference_row_slice(codes, row_idx, width);
        let distance =
            reference_symmetric_distance(code, center, width, codebook_size, codeword_distances);
        if distance < *best_distance {
            *best_distance = distance;
        }
    }
}

fn reference_assign_codes(
    codes: &[u8],
    centers: &[u8],
    rows: usize,
    width: usize,
    codebook_size: usize,
    k: usize,
    codeword_distances: &[f32],
) -> (Vec<usize>, Vec<f32>) {
    let lookup_tables =
        reference_build_lookup_tables(centers, width, codebook_size, k, codeword_distances);
    let mut labels = vec![0usize; rows];
    let mut distances = vec![0.0f32; rows];
    let mut buffer = vec![0.0f32; k];

    for row_idx in 0..rows {
        let code_row = reference_row_slice(codes, row_idx, width);
        let first_offset = (code_row[0] as usize) * k;
        buffer.copy_from_slice(&lookup_tables[first_offset..first_offset + k]);
        for subspace in 1..width {
            let row_offset = (subspace * codebook_size + code_row[subspace] as usize) * k;
            for (acc, value) in buffer
                .iter_mut()
                .zip(lookup_tables[row_offset..row_offset + k].iter())
            {
                *acc += *value;
            }
        }
        let (best_label, best_distance) = reference_argmin(&buffer);
        labels[row_idx] = best_label;
        distances[row_idx] = best_distance;
    }

    (labels, distances)
}

fn reference_update_centers(
    codes: &[u8],
    labels: &[usize],
    distances: &[f32],
    previous_centers: ndarray::ArrayView2<'_, u8>,
    width: usize,
    codebook_size: usize,
    k: usize,
    codeword_distances: &[f32],
) -> Array2<u8> {
    let mut centers = previous_centers.to_owned();
    let mut cluster_sizes = vec![0usize; k];
    for &label in labels {
        cluster_sizes[label] += 1;
    }

    for subspace in 0..width {
        let mut counts = vec![0.0f32; k * codebook_size];
        for (row_idx, &cluster) in labels.iter().enumerate() {
            let code = codes[row_idx * width + subspace] as usize;
            counts[cluster * codebook_size + code] += 1.0;
        }

        let distance_offset = subspace * codebook_size * codebook_size;
        let mut scores = vec![0.0f32; codebook_size];
        for cluster in 0..k {
            if cluster_sizes[cluster] == 0 {
                continue;
            }
            scores.fill(0.0);
            let count_row = &counts[cluster * codebook_size..(cluster + 1) * codebook_size];
            for (query_code, &count) in count_row.iter().enumerate() {
                if count == 0.0 {
                    continue;
                }
                let row_start = distance_offset + query_code * codebook_size;
                for code in 0..codebook_size {
                    scores[code] += codeword_distances[row_start + code] * count;
                }
            }
            let (best_code, _) = reference_argmin(&scores);
            centers[[cluster, subspace]] = best_code as u8;
        }
    }

    let empty_clusters: Vec<usize> = cluster_sizes
        .iter()
        .enumerate()
        .filter_map(|(cluster, &size)| (size == 0).then_some(cluster))
        .collect();
    if empty_clusters.is_empty() {
        return centers;
    }

    let mut farthest_points: Vec<usize> = (0..labels.len()).collect();
    farthest_points.sort_by(|&left, &right| {
        distances[right]
            .partial_cmp(&distances[left])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    for (cluster, row_idx) in empty_clusters.into_iter().zip(farthest_points.into_iter()) {
        let start = row_idx * width;
        let end = start + width;
        centers
            .row_mut(cluster)
            .assign(&ndarray::ArrayView1::from(&codes[start..end]));
    }

    centers
}

fn reference_codeword_distances(codewords: ndarray::ArrayView3<'_, f32>) -> Vec<f32> {
    let m = codewords.shape()[0];
    let ks = codewords.shape()[1];
    let ds = codewords.shape()[2];
    let mut output = vec![0.0f32; m * ks * ks];
    for subspace in 0..m {
        for left in 0..ks {
            for right in 0..ks {
                let mut distance = 0.0;
                for dim in 0..ds {
                    let diff = codewords[[subspace, left, dim]] - codewords[[subspace, right, dim]];
                    distance += diff * diff;
                }
                output[reference_distance_index(subspace, left, right, ks)] = distance;
            }
        }
    }
    output
}

fn reference_build_lookup_tables(
    centers: &[u8],
    width: usize,
    codebook_size: usize,
    k: usize,
    codeword_distances: &[f32],
) -> Vec<f32> {
    let mut lookup_tables = vec![0.0f32; width * codebook_size * k];
    for subspace in 0..width {
        for query_code in 0..codebook_size {
            let target_offset = (subspace * codebook_size + query_code) * k;
            for cluster in 0..k {
                let center_code = centers[cluster * width + subspace] as usize;
                lookup_tables[target_offset + cluster] = codeword_distances
                    [reference_distance_index(subspace, query_code, center_code, codebook_size)];
            }
        }
    }
    lookup_tables
}

fn reference_symmetric_distance(
    left: &[u8],
    right: &[u8],
    width: usize,
    codebook_size: usize,
    codeword_distances: &[f32],
) -> f32 {
    let mut distance = 0.0;
    for subspace in 0..width {
        distance += codeword_distances[reference_distance_index(
            subspace,
            left[subspace] as usize,
            right[subspace] as usize,
            codebook_size,
        )];
    }
    distance
}

fn reference_distance_index(
    subspace: usize,
    left: usize,
    right: usize,
    codebook_size: usize,
) -> usize {
    (subspace * codebook_size + left) * codebook_size + right
}

fn reference_row_slice(codes: &[u8], row_idx: usize, width: usize) -> &[u8] {
    let start = row_idx * width;
    let end = start + width;
    &codes[start..end]
}

fn reference_argmin(values: &[f32]) -> (usize, f32) {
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
