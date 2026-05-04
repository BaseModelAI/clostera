use ndarray::Array1;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::autok::{AutoKMethod, analyze_k_candidates as analyze_k_candidates_impl};
use crate::error::ClosteraError;
use crate::simd::simd_runtime_label;
use crate::{DenseKMeans, InitMethod, PqKMeans, ProductQuantizer};

fn to_py_err(error: ClosteraError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

#[pyfunction]
fn simd_runtime() -> &'static str {
    simd_runtime_label()
}

#[pyclass(module = "clostera._clostera", name = "_RustProductQuantizer")]
pub struct PyProductQuantizer {
    inner: ProductQuantizer,
}

#[pymethods]
impl PyProductQuantizer {
    #[new]
    #[pyo3(signature = (num_subquantizers, codebook_size=256, iterations=20, seed=0, opq_iterations=0))]
    fn new(
        num_subquantizers: usize,
        codebook_size: usize,
        iterations: usize,
        seed: u64,
        opq_iterations: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ProductQuantizer::new(
                num_subquantizers,
                codebook_size,
                iterations,
                seed,
                opq_iterations,
            )
            .map_err(to_py_err)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (codewords, rotation=None, iterations=20, seed=0, opq_iterations=0))]
    fn from_codewords(
        codewords: PyReadonlyArray3<'_, f32>,
        rotation: Option<PyReadonlyArray2<'_, f32>>,
        iterations: usize,
        seed: u64,
        opq_iterations: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ProductQuantizer::from_codewords(
                codewords.as_array().to_owned(),
                rotation.map(|value| value.as_array().to_owned()),
                iterations,
                seed,
                opq_iterations,
            )
            .map_err(to_py_err)?,
        })
    }

    fn fit(&mut self, data: PyReadonlyArray2<'_, f32>) -> PyResult<()> {
        self.inner.fit(data.as_array()).map_err(to_py_err)
    }

    fn fit_weighted(
        &mut self,
        data: PyReadonlyArray2<'_, f32>,
        sample_weight: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<()> {
        self.inner
            .fit_weighted(data.as_array(), sample_weight.as_array())
            .map_err(to_py_err)
    }

    fn encode<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let codes = self.inner.encode(data.as_array()).map_err(to_py_err)?;
        Ok(codes.into_pyarray(py))
    }

    fn decode<'py>(
        &self,
        py: Python<'py>,
        codes: PyReadonlyArray2<'py, u8>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let decoded = self.inner.decode(codes.as_array()).map_err(to_py_err)?;
        Ok(decoded.into_pyarray(py))
    }

    #[getter]
    fn codewords<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        Ok(self
            .inner
            .codewords()
            .map_err(to_py_err)?
            .to_owned()
            .into_pyarray(py))
    }

    #[getter]
    fn num_subquantizers(&self) -> usize {
        self.inner.num_subquantizers()
    }

    #[getter]
    fn codebook_size(&self) -> usize {
        self.inner.codebook_size()
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations()
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed()
    }

    #[getter]
    fn opq_iterations(&self) -> usize {
        self.inner.opq_iterations()
    }

    #[getter]
    fn subdim(&self) -> PyResult<usize> {
        self.inner.subdim().map_err(to_py_err)
    }

    #[getter]
    fn rotation<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f32>>> {
        self.inner
            .rotation()
            .map(|rotation| rotation.to_owned().into_pyarray(py))
    }
}

#[pyclass(module = "clostera._clostera", name = "_RustPQKMeans")]
pub struct PyPqKMeans {
    inner: PqKMeans,
}

#[pyclass(module = "clostera._clostera", name = "_RustDenseKMeans")]
pub struct PyDenseKMeans {
    inner: DenseKMeans,
}

#[pymethods]
impl PyDenseKMeans {
    #[new]
    #[pyo3(signature = (k, iterations=20, seed=0, verbose=false, init="kmeans++", early_stopping=false, spherical=false))]
    fn new(
        k: usize,
        iterations: usize,
        seed: u64,
        verbose: bool,
        init: &str,
        early_stopping: bool,
        spherical: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: DenseKMeans::new(
                k,
                iterations,
                seed,
                verbose,
                InitMethod::parse(init).map_err(to_py_err)?,
                early_stopping,
                spherical,
            )
            .map_err(to_py_err)?,
        })
    }

    fn fit(&mut self, data: PyReadonlyArray2<'_, f32>) -> PyResult<()> {
        self.inner.fit(data.as_array()).map_err(to_py_err)
    }

    fn fit_predict<'py>(
        &mut self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        self.inner.fit(data.as_array()).map_err(to_py_err)?;
        let output = Array1::from_iter(
            self.inner
                .labels()
                .iter()
                .copied()
                .map(|label| label as u32),
        );
        Ok(output.into_pyarray(py))
    }

    fn predict<'py>(
        &self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let labels = self.inner.predict(data.as_array()).map_err(to_py_err)?;
        let output = Array1::from_iter(labels.into_iter().map(|label| label as u32));
        Ok(output.into_pyarray(py))
    }

    fn set_cluster_centers(&mut self, centers: PyReadonlyArray2<'_, f32>) -> PyResult<()> {
        self.inner
            .set_centers(centers.as_array().to_owned())
            .map_err(to_py_err)
    }

    #[getter]
    fn cluster_centers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        Ok(self
            .inner
            .centers()
            .map_err(to_py_err)?
            .to_owned()
            .into_pyarray(py))
    }

    #[getter]
    fn labels<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        let output = Array1::from_iter(
            self.inner
                .labels()
                .iter()
                .copied()
                .map(|label| label as u32),
        );
        output.into_pyarray(py)
    }

    #[getter]
    fn inertia_history<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from_vec(self.inner.inertia_history().to_vec()).into_pyarray(py)
    }

    #[getter]
    fn k(&self) -> usize {
        self.inner.k()
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations()
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed()
    }

    #[getter]
    fn verbose(&self) -> bool {
        self.inner.verbose()
    }

    #[getter]
    fn spherical(&self) -> bool {
        self.inner.spherical()
    }
}

#[pymethods]
impl PyPqKMeans {
    #[new]
    #[pyo3(signature = (codewords, k, iterations=20, seed=0, verbose=false, lookup_table_bytes=1_073_741_824, rotation=None, init="farthest_first", early_stopping=false, spherical=false))]
    fn new(
        codewords: PyReadonlyArray3<'_, f32>,
        k: usize,
        iterations: usize,
        seed: u64,
        verbose: bool,
        lookup_table_bytes: usize,
        rotation: Option<PyReadonlyArray2<'_, f32>>,
        init: &str,
        early_stopping: bool,
        spherical: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: PqKMeans::new_with_options_and_spherical(
                codewords.as_array().to_owned(),
                rotation.map(|value| value.as_array().to_owned()),
                k,
                iterations,
                seed,
                verbose,
                lookup_table_bytes,
                InitMethod::parse(init).map_err(to_py_err)?,
                early_stopping,
                spherical,
            )
            .map_err(to_py_err)?,
        })
    }

    fn fit(&mut self, codes: PyReadonlyArray2<'_, u8>) -> PyResult<()> {
        self.inner.fit(codes.as_array()).map_err(to_py_err)
    }

    fn fit_adc(&mut self, codes: PyReadonlyArray2<'_, u8>) -> PyResult<()> {
        self.inner.fit_adc(codes.as_array()).map_err(to_py_err)
    }

    fn fit_hybrid(
        &mut self,
        codes: PyReadonlyArray2<'_, u8>,
        vectors: PyReadonlyArray2<'_, f32>,
        refine_exact_top_l: usize,
    ) -> PyResult<()> {
        self.inner
            .fit_hybrid(codes.as_array(), vectors.as_array(), refine_exact_top_l)
            .map_err(to_py_err)
    }

    #[staticmethod]
    #[pyo3(signature = (codewords, codes, candidate_ks, iterations=20, seed=0, verbose=false, lookup_table_bytes=1_073_741_824, sample_rows=16_384, method="bic"))]
    fn analyze_k_candidates<'py>(
        py: Python<'py>,
        codewords: PyReadonlyArray3<'_, f32>,
        codes: PyReadonlyArray2<'_, u8>,
        candidate_ks: Vec<usize>,
        iterations: usize,
        seed: u64,
        verbose: bool,
        lookup_table_bytes: usize,
        sample_rows: usize,
        method: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let analysis = analyze_k_candidates_impl(
            codewords.as_array().to_owned(),
            codes.as_array(),
            &candidate_ks,
            iterations,
            seed,
            verbose,
            lookup_table_bytes,
            sample_rows,
        )
        .map_err(to_py_err)?;
        let requested_method = AutoKMethod::parse(method).map_err(to_py_err)?;
        let selected = analysis.select(requested_method).map_err(to_py_err)?;

        let selected_by_method = PyDict::new(py);
        for name in AutoKMethod::variants() {
            let selection = analysis
                .select(AutoKMethod::parse(name).map_err(to_py_err)?)
                .map_err(to_py_err)?;
            selected_by_method.set_item(name, selection.k)?;
        }

        let output = PyDict::new(py);
        output.set_item(
            "candidate_ks",
            Array1::from_iter(
                analysis
                    .candidate_ks
                    .iter()
                    .copied()
                    .map(|value| value as u32),
            )
            .into_pyarray(py),
        )?;
        output.set_item(
            "inertia",
            Array1::from_vec(analysis.inertia).into_pyarray(py),
        )?;
        output.set_item("bic", Array1::from_vec(analysis.bic).into_pyarray(py))?;
        output.set_item(
            "davies_bouldin",
            Array1::from_vec(analysis.davies_bouldin).into_pyarray(py),
        )?;
        output.set_item(
            "centroid_silhouette",
            Array1::from_vec(analysis.centroid_silhouette).into_pyarray(py),
        )?;
        output.set_item("elbow", Array1::from_vec(analysis.elbow).into_pyarray(py))?;
        output.set_item(
            "min_cluster_size",
            Array1::from_iter(
                analysis
                    .min_cluster_size
                    .into_iter()
                    .map(|value| value as u32),
            )
            .into_pyarray(py),
        )?;
        output.set_item(
            "max_cluster_size",
            Array1::from_iter(
                analysis
                    .max_cluster_size
                    .into_iter()
                    .map(|value| value as u32),
            )
            .into_pyarray(py),
        )?;
        output.set_item("sample_size", analysis.sample_size)?;
        output.set_item("selected_method", selected.method.as_str())?;
        output.set_item("selected_index", selected.index)?;
        output.set_item("selected_k", selected.k)?;
        output.set_item("selected_by_method", selected_by_method)?;
        Ok(output)
    }

    fn predict<'py>(
        &self,
        py: Python<'py>,
        codes: PyReadonlyArray2<'py, u8>,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let labels = self.inner.predict(codes.as_array()).map_err(to_py_err)?;
        let output = Array1::from_iter(labels.into_iter().map(|label| label as u32));
        Ok(output.into_pyarray(py))
    }

    fn predict_adc<'py>(
        &self,
        py: Python<'py>,
        codes: PyReadonlyArray2<'py, u8>,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let labels = self
            .inner
            .predict_adc(codes.as_array())
            .map_err(to_py_err)?;
        let output = Array1::from_iter(labels.into_iter().map(|label| label as u32));
        Ok(output.into_pyarray(py))
    }

    fn predict_hybrid<'py>(
        &self,
        py: Python<'py>,
        codes: PyReadonlyArray2<'py, u8>,
        vectors: PyReadonlyArray2<'py, f32>,
        refine_exact_top_l: usize,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let labels = self
            .inner
            .predict_hybrid(codes.as_array(), vectors.as_array(), refine_exact_top_l)
            .map_err(to_py_err)?;
        let output = Array1::from_iter(labels.into_iter().map(|label| label as u32));
        Ok(output.into_pyarray(py))
    }

    fn fit_predict<'py>(
        &mut self,
        py: Python<'py>,
        codes: PyReadonlyArray2<'py, u8>,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        self.inner.fit(codes.as_array()).map_err(to_py_err)?;
        let output = Array1::from_iter(
            self.inner
                .labels()
                .iter()
                .copied()
                .map(|label| label as u32),
        );
        Ok(output.into_pyarray(py))
    }

    fn fit_predict_adc<'py>(
        &mut self,
        py: Python<'py>,
        codes: PyReadonlyArray2<'py, u8>,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        self.inner.fit_adc(codes.as_array()).map_err(to_py_err)?;
        let output = Array1::from_iter(
            self.inner
                .labels()
                .iter()
                .copied()
                .map(|label| label as u32),
        );
        Ok(output.into_pyarray(py))
    }

    fn fit_predict_hybrid<'py>(
        &mut self,
        py: Python<'py>,
        codes: PyReadonlyArray2<'py, u8>,
        vectors: PyReadonlyArray2<'py, f32>,
        refine_exact_top_l: usize,
    ) -> PyResult<Bound<'py, PyArray1<u32>>> {
        self.inner
            .fit_hybrid(codes.as_array(), vectors.as_array(), refine_exact_top_l)
            .map_err(to_py_err)?;
        let output = Array1::from_iter(
            self.inner
                .labels()
                .iter()
                .copied()
                .map(|label| label as u32),
        );
        Ok(output.into_pyarray(py))
    }

    fn set_cluster_centers(&mut self, centers: PyReadonlyArray2<'_, u8>) -> PyResult<()> {
        self.inner
            .set_cluster_centers(centers.as_array().to_owned())
            .map_err(to_py_err)
    }

    fn set_dense_cluster_centers(&mut self, centers: PyReadonlyArray2<'_, f32>) -> PyResult<()> {
        self.inner
            .set_dense_cluster_centers(centers.as_array().to_owned())
            .map_err(to_py_err)
    }

    #[getter]
    fn cluster_centers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u8>>> {
        Ok(self
            .inner
            .cluster_centers()
            .map_err(to_py_err)?
            .to_owned()
            .into_pyarray(py))
    }

    #[getter]
    fn dense_cluster_centers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        Ok(self
            .inner
            .dense_cluster_centers()
            .map_err(to_py_err)?
            .to_owned()
            .into_pyarray(py))
    }

    #[getter]
    fn labels<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        let output = Array1::from_iter(
            self.inner
                .labels()
                .iter()
                .copied()
                .map(|label| label as u32),
        );
        output.into_pyarray(py)
    }

    #[getter]
    fn inertia_history<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from_vec(self.inner.inertia_history().to_vec()).into_pyarray(py)
    }

    #[getter]
    fn codewords<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f32>> {
        self.inner.codewords().to_owned().into_pyarray(py)
    }

    #[getter]
    fn k(&self) -> usize {
        self.inner.k()
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations()
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed()
    }

    #[getter]
    fn verbose(&self) -> bool {
        self.inner.verbose()
    }

    #[getter]
    fn lookup_table_bytes(&self) -> usize {
        self.inner.lookup_table_bytes()
    }
}

#[pymodule]
fn _clostera(_py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyProductQuantizer>()?;
    module.add_class::<PyDenseKMeans>()?;
    module.add_class::<PyPqKMeans>()?;
    module.add_function(wrap_pyfunction!(simd_runtime, module)?)?;
    Ok(())
}
