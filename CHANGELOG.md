# Changelog

## Unreleased

* `ArrayMapper` uses a hash lookup (`pandas.Index.get_indexer`) instead of a sparse matrix indexed by value. On ecoinvent 3.12 indices, building a mapper and mapping once is 2.5–3.5x faster, and repeated `map_array` calls are 4–8x faster. `map_array` now always returns `int64` (before, it returned the input dtype, so -1 wrapped around for unsigned inputs and small dtypes could overflow). Non-integer input arrays now raise `TypeError` in both `ArrayMapper()` and `map_array()`, and big-endian input arrays are supported. The `ArrayMapper.matrix` attribute is removed.

## [1.0] - 2026-11-20

* Merge [#59](https://github.com/brightway-lca/matrix_utils/pull/59): Support [bw_processing 2.0](https://github.com/brightway-lca/bw_processing) and stats_arrays 5; these are now the minimum versions (`bw_processing>=2.0`, `stats_arrays>=5.0.1`). `bw_processing.UNCERTAINTY_DTYPE` now has float64 fields, and `MappedMatrix.input_uncertainties()` casts distributions arrays with float32 fields or a different field order (e.g. from older datapackages or `stats_arrays.UncertaintyBase.from_dicts`) to `UNCERTAINTY_DTYPE` instead of raising `TypeError`. New helper `matrix_utils.utils.as_uncertainty_array`. stats_arrays 5 uses `numpy.random.default_rng`, so **a given seed produces different Monte Carlo samples than with stats_arrays 4**. Invalid seeds (outside `[0, 2**32)`) are now checked by matrix_utils and raise `ValueError` whether or not `derive_group_seeds` is used.
* Merge [#53](https://github.com/brightway-lca/matrix_utils/pull/53): Drop support for Python 3.9 (end-of-life since October 2025, and no longer available on the `ubuntu-latest` GitHub runner)
* Merge [#54](https://github.com/brightway-lca/matrix_utils/pull/54): Drop support for Python 3.10 (end-of-life since October 2026)
* Merge [#52](https://github.com/brightway-lca/matrix_utils/pull/52): Fix [#50](https://github.com/brightway-lca/matrix_utils/issues/50): New `derive_group_seeds` argument for `MappedMatrix` and `MappedMatrixDict`, default `True`. Each resource group now gets its own RNG seed, derived deterministically from the base seed (`seed_override` or the datapackage `seed`), the matrix label, the `MappedMatrixDict` key (if any), and the group label. Previously every resource group was seeded identically, so groups with the same number of uncertain parameters of each distribution type drew perfectly rank-correlated samples. Results remain reproducible, but **a given seed now produces different samples than in previous releases**; pass `derive_group_seeds=False` to get the old behaviour. Indexer seeding for array datapackages is unchanged. See also [brightway2-calc #189](https://github.com/brightway-lca/brightway2-calc/issues/189).
* Merge [#55](https://github.com/brightway-lca/matrix_utils/pull/55): Faster matrix rebuilding (closes [#51](https://github.com/brightway-lca/matrix_utils/issues/51)). `MappedMatrix` caches each resource group's positions in `matrix.data` and writes there directly instead of using scipy's fancy indexing. `ResourceGroup` precomputes its masks, flip and rescale, and sums intra-package duplicates with `np.bincount`. Results are unchanged, except that float32 data with summed duplicates is now added in float64 before rounding back to float32. If the matrix structure is replaced, the cached positions are recomputed. If it can't be used (not canonical CSR, or missing elements), rebuilding falls back to the old method.
* Merge [#55](https://github.com/brightway-lca/matrix_utils/pull/55): **Breaking:** new `MappedMatrix` parameter `fixed_structure`, default `True`. The `indices` and `indptr` arrays of `MappedMatrix.matrix` are made read-only, so changing the sparsity structure in place, e.g. `mm.matrix.eliminate_zeros()`, now raises `ValueError`. Work on `mm.matrix.copy()` instead, or pass `fixed_structure=False`. Inserting new elements and `setdiag()` still work, as scipy replaces the arrays; the new arrays are made read-only at the next rebuild.
* Merge [#55](https://github.com/brightway-lca/matrix_utils/pull/55): `ResourceGroup` copies the flip and rescale arrays when indices are mapped. `calculate()`, the `flip` and `rescale` properties, and `MappedMatrix.input_flip_vector()` and `input_rescale_vector()` all use these copies, so changing the datapackage arrays afterwards has no effect.
* Merge [#55](https://github.com/brightway-lca/matrix_utils/pull/55): `ResourceGroup.calculate()` raises `ValueError` if the data doesn't have the same length as the indices. Before, this raised `IndexError` only if some elements were masked.
* Merge [#55](https://github.com/brightway-lca/matrix_utils/pull/55): Removed the unused `matrix_utils.aggregation` module (`aggregate_with_sparse`) and the `ResourceGroup.count` attribute.
* Merge [#48](https://github.com/brightway-lca/matrix_utils/pull/48): Faster group filtering when building matrices from datapackages with many resource groups. `filter_groups_for_packages` now checks only each group's own resources instead of scanning the whole package for every group, which was quadratic in the number of groups. Also fixes a `KeyError: 'group'` when a resource has `matrix` set but no `group` key. Thanks @simonvanlierde!
* Test on Python 3.14 and 3.15 ([#57](https://github.com/brightway-lca/matrix_utils/pull/57)). Packaging and CI maintenance: [#47](https://github.com/brightway-lca/matrix_utils/pull/47), [#49](https://github.com/brightway-lca/matrix_utils/pull/49), [#56](https://github.com/brightway-lca/matrix_utils/pull/56), [#58](https://github.com/brightway-lca/matrix_utils/pull/58).

## [0.9] - 2026-07-12

* Merge [#45](https://github.com/brightway-lca/matrix_utils/pull/45): Expose reference (production) exchange arrays from [bw_processing #108](https://github.com/brightway-lca/bw_processing/pull/108). New `ResourceGroup` properties `has_reference`, `reference`, and `reference_current`. Requires `bw_processing>=1.6`.

## [0.8] - 2026-06-04

* Merge [#42](https://github.com/brightway-lca/matrix_utils/pull/42): Rename `scale_array` to `rescale_array`, tracking [bw_processing #104](https://github.com/brightway-lca/bw_processing/pull/104). Adds `ResourceGroup.rescale_current` and `MappedMatrix.input_rescale_vector()`.
* Merge [#41](https://github.com/brightway-lca/matrix_utils/pull/41): Add `params_array` support from [bw_processing #93](https://github.com/brightway-lca/bw_processing/pull/93). New `ResourceGroup` properties `has_params`, `params_current`, `has_param_labels`, and `param_labels`; new `MappedMatrix.input_params()` method.
* Merge [#40](https://github.com/brightway-lca/matrix_utils/pull/40): Fix `input_uncertainties` crashing when an array group has no flip array (closes [#8](https://github.com/brightway-lca/matrix_utils/issues/8))
* Merge [#38](https://github.com/brightway-lca/matrix_utils/pull/38): `NaN` values in data vectors/arrays are skipped during matrix insertion, preserving earlier package values
* Merge [#37](https://github.com/brightway-lca/matrix_utils/pull/37): Add data access convenience methods (`input_raw_indices`, `input_flip_vector`, `input_provenance`, `n_elements_dropped`, `group`)
* Merge [#36](https://github.com/brightway-lca/matrix_utils/pull/36): Improve access to indexer values (`indexers`, `local_indexers`, `indexers_by_type`, `indexers_are_unique`)

### [0.7.1] - 2026-03-20

* Fix all elements being masked return sparse matrix instead of array when indexing

### [0.7.0] - 2026-02-27

* Merge [#33](https://github.com/brightway-lca/matrix_utils/pull/33): Speed up large-index mapping by avoiding repeated unique and using fast integer dedupicator. Thanks @romainsacchi!

### [0.6.3] - 2026-02-23

* Fix [#32](https://github.com/brightway-lca/matrix_utils/issues/32): Replace deprecated `.A1` property on scipy sparse matrices

### [0.6.2] - 2025-08-06

* Fix [#27](https://github.com/brightway-lca/matrix_utils/issues/27): Release `0.6.1` broke Python `3.9` compatibility

### [0.6.1] - 2025-08-06

* Fix [#26](https://github.com/brightway-lca/matrix_utils/issues/26): `AllArraysEmpty` error is incomprehensible
* Switch to absolute internal imports

## [0.6] - 2024-11-01

* New array mapping implementation using sparse matrices which is ~100x faster and allows for very large input values

## [0.5] - 2024-08-20

* Default is now 64 bit integers for indexing; compatible with `bw_processing` 1.0

### [0.4.3] - 2024-06-04

* Allow `MappedMatrixDict` to take extra `kwargs` for compatiblity with custom matrix classes

### [0.4.2] - 2024-06-04

* Fix diagonal `MappedMatrixDict` - `col_mapper` is not required
* Unroll tuples when multiplying `SparseMatrixDict`
* Switch from `fs` to `fsspec` (following `bw_processing`)

### [0.4.1] - 2023-12-18

* Allow passing `MappedMatrix` subclass to `MappedMatrixDict`

## [0.4] - 2023-12-07

* Add `SparseMatrixDict`
* Defined matrix multiplication for `MappedMatrixDict`

## [0.3] - 2023-10-25

* Add `MappedMatrixDict` class for `MultiLCA`

### [0.2.5] - 2022-05-21

* Add functions to reset indexers directly and on `MappedMatrix`

### [0.2.4] - 2022-05-15

* Avoid `StopIteration` errors on empty combinatorial filtered datapackages

### [0.2.3] - 2022-02-02

* Fix an error where the previous attribute `current_data` was not consistently changed to `data_current`

### [0.2.2] - 2021-11-26

* Fix an error raised when a `ResourceGroup` was empty after masking

### [0.2.1] - 2021-11-26

* Add `input_provenance` function on showing from which datapackage and resource group data comes from

## [0.2] - 2021-11-25

### Added attributes in `MappedMatrix` for sensitivity analysis

Added the following attributes to `MappedMatrix`:

* `input_data_vector`: The stacked data vector from all resource groups.
* `input_row_col_indices`: The stacked indices structured array (with columns `row` and `col`) from all resource groups.
* `input_indexer_vector`: A vector of values from the resource group indexers. This array flattens value from combinatorial indexers, be careful that you understand the values.
* `input_uncertainties`: The stacked distributions structured array (dtype `bw_processing.UNCERTAINTY_DTYPE`) from all resource groups. See the documentation for how this works with arrays and interfaces.

Note that these values are before any aggregation policies are applied, i.e. values to be placed in the same matrix cell are not summed or overwritten.

### Changed attributes in `ResourceGroup`

Rewrote basic functionality of `ResourceGroup` to make it clear what data was masked and was wasn't. Removed `raw_indices`, `indices`, `raw_flip`, `row`, `col`, and `data`. We now use a uniform naming convention for `data`, `row`, and `col`:

* `data_original`: The data as it is present in the datapackage, before masking.
* `data_current`: The data sample used (before aggregation) to build the matrix. It is both masked and flipped.
* `row|col_mapped`: Mapped row and column indices. Has the same length as the datapackage resource, but uses `-1` for values which weren't mapped.
* `row|col_masked`: The data after the custom filter and mapping mask have been applied.
* `row|col_matrix`: Row and column indices (but not data) for insertion into the matrix. These indices are after aggregation within the resource group (if any).

`flip` is always masked. `current_data` is now `data_current` (to be consistent with the naming convention), and is both masked and flipped, but not aggregated.

`.indices` are removed, use `.get_indices_data()`.

### [0.1.4] - 2021-10-20

* Add `transpose` flag when creating matrices

### [0.1.3] - 2021-06-16

* Allow array data with `use_distrbutions` (instead of raising an error)

### [0.1.2] - 2021-06-15

* Fix bug in boolean logic order of operations in `has_relevant_data`

### [0.1.1] - 2021-06-02

* Add `custom_filter` argument to filter out some package data based on indices values.
* Add `indexer_override` argument for custom indexers.
* Respect existing indexers on datapackages.
* `filter_groups_for_packages` as a separate utility function instead of in `DataPackage` class.
* Allow creation of `(0,0)` matrices if no data arrays are present.

## [0.1] - 2021-05-19

First complete public release.
