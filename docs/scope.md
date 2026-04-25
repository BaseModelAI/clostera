# Scope

`clostera` is a clustering library for high-dimensional vector data. The relevant competitive frontier is narrower than the generic "vector search" ecosystem, and the benchmarks in this repository follow that boundary explicitly.

## Actual contender

- **FAISS** (`faiss.Kmeans`, `faiss.ProductQuantizer`, `faiss.OPQMatrix`, `faiss.IndexIVFPQ`) is the benchmark that matters. Its CPU paths are mature, threaded, and routinely used at billion scale on single machines.

## Adjacent but out of scope

These projects are ANN libraries, not clustering libraries. They may cluster internally, but they do not expose a clustering API or report clustering quality metrics:

- ScaNN
- hnswlib
- DiskANN
- Annoy
- NMSLIB
- NGT
- SPTAG

## Downstream consumers, not contenders

- Milvus
- Qdrant
- Weaviate
- Vespa
- pgvector

These systems wrap FAISS or related indexing libraries. They are not the clustering implementation itself.

## Doesn't scale to the target regime

- `sklearn.KMeans`
- `sklearn.MiniBatchKMeans`
- HDBSCAN / DBSCAN / OPTICS
- BIRCH
- spectral or agglomerative clustering

`MiniBatchKMeans` remains in the benchmark suite as a sanity baseline at `<= 1M` rows only.

## Excluded by the tagline

- GPU-only baselines such as RAPIDS cuML / cuVS
- distributed clustering stacks such as Spark MLlib, Dask-ML, or Ray

The headline claim for this project is single-machine CPU clustering.

## Historical baseline

The original `pqkmeans` repository remains in the suite for continuity and for regression tracking against the 2017-era reference implementation, but it is not the headline comparison anymore.
