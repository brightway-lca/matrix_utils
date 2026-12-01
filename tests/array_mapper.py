import numpy as np
import pytest

import matrix_utils.array_mapper as array_mapper_module
from matrix_utils.array_mapper import ArrayMapper
from matrix_utils.errors import EmptyArray


def test_initial_setup():
    inpt = np.array([1, 2, 3, 6, 9, 12, 9, 6, 5])
    am = ArrayMapper(array=inpt)
    expected = np.array([0, 1, 2, 4, 5, 6, 5, 4, 3])
    assert np.allclose(am.map_array(inpt), expected)


def test_with_large_values():
    inpt = np.array([1288834974657, 2288834974657, 3488834974657, 3288834974657])
    am = ArrayMapper(array=inpt)
    given = np.array([1288834974657, 228883474657, 3288834974657, 3488834974657])
    expected = np.array([0, -1, 2, 3])
    assert np.allclose(am.map_array(given), expected)


def test_float_indices_raises_error():
    inpt = np.array([1, 2, 3, 6.0])
    with pytest.raises(TypeError):
        ArrayMapper(array=inpt)


def test_conversion_to_dict():
    inpt = np.array([1, 2, 3, 6, 9, 12, 9, 6, 5])
    am = ArrayMapper(array=inpt)
    expected = {1: 0, 2: 1, 3: 2, 5: 3, 6: 4, 9: 5, 12: 6}
    assert am.to_dict() == expected


def test_negative_error_instantiation():
    inpt = np.array([1, 2, 3, 6, -9, 12, 9, 6, 5])
    with pytest.raises(ValueError):
        ArrayMapper(array=inpt)


def test_negative_error_mapping():
    inpt = np.array([1, 2, 3, 6, 9, 12, 9, 6, 5])
    inpt2 = np.array([1, 2, 3, 6, -9, 12, 9, 6, 5])
    am = ArrayMapper(array=inpt)
    with pytest.raises(ValueError):
        am.map_array(inpt2)


def test_one_dimensional_input():
    inpt = np.array([[1, 2, 3, 6, 9], [12, 9, 6, 5, 1]])
    with pytest.raises(ValueError):
        ArrayMapper(array=inpt)


def test_mapping_missing_values():
    inpt = np.array([1, 2, 3, 6, 9, 12, 9, 6, 5])
    am = ArrayMapper(array=inpt)
    given = np.array([1, 3, 2, 4])
    result = am.map_array(given)
    assert np.allclose(result, [0, 2, 1, -1])


def test_mapping_out_of_bounds():
    inpt = np.array([1, 2, 3, 6, 9, 12, 9, 6, 5])
    am = ArrayMapper(array=inpt)
    given = np.array([1, 3, 2, 400])
    result = am.map_array(given)
    assert np.allclose(result, [0, 2, 1, -1])


def test_empty_array_error():
    with pytest.raises(EmptyArray):
        ArrayMapper(array=np.array([], dtype=int))


def test_empty_array_ok():
    am = ArrayMapper(array=np.array([], dtype=int), empty_ok=True)
    assert am.array.shape == (0,)
    assert am.empty_input


def test_empty_mapper_maps_to_missing_values():
    am = ArrayMapper(array=np.array([], dtype=int), empty_ok=True)
    result = am.map_array(np.array([0, 42], dtype=int))
    assert np.array_equal(result, np.array([-1, -1]))


def test_reverse_dict():
    am = ArrayMapper(array=np.array([10, 20, 10, 30]))
    assert am.reverse_dict() == {0: 10, 1: 20, 2: 30}


def test_all_values_exceed_max_value():
    # Regression test for an earlier sparse-matrix implementation which returned
    # the wrong shape when no lookup value was within range.
    am = ArrayMapper(array=np.array([1, 2, 3]))
    result = am.map_array(np.array([100, 200, 300]))
    assert np.array_equal(result, [-1, -1, -1])


def test_mixed_in_range_and_out_of_range():
    # Some values in range, some beyond max_value — make sure both are handled.
    am = ArrayMapper(array=np.array([1, 3, 5]))
    result = am.map_array(np.array([1, 99, 3, 88, 5]))
    assert np.array_equal(result, [0, -1, 1, -1, 2])


def test_large_integer_array_pandas_fallback(monkeypatch):
    # Trigger the large integer optimization branch and force fallback
    inpt = np.tile(np.array([5, 2, 7, 2, 5], dtype=np.int64), 25_000)

    def raise_type_error(_):
        raise TypeError("boom")

    monkeypatch.setattr(array_mapper_module.pd, "unique", raise_type_error)

    am = ArrayMapper(array=inpt)
    assert np.array_equal(am.array, np.array([2, 5, 7]))


def reference_mapping(source: np.ndarray, lookup: np.ndarray) -> np.ndarray:
    """Slow but obviously correct implementation to compare against."""
    mapping = {int(value): index for index, value in enumerate(sorted(set(source.tolist())))}
    return np.array([mapping.get(int(value), -1) for value in lookup.tolist()], dtype=np.int64)


def test_float_indices_raises_error_map_array():
    am = ArrayMapper(array=np.array([1, 2, 3]))
    with pytest.raises(TypeError):
        am.map_array(np.array([1.0, 2.0]))


@pytest.mark.parametrize("dtype", [bool, object, np.float32, "U5"])
def test_non_integer_dtypes_raise_error(dtype):
    with pytest.raises(TypeError):
        ArrayMapper(array=np.array([1, 0], dtype=dtype))


def test_one_dimensional_input_map_array():
    am = ArrayMapper(array=np.array([1, 2, 3]))
    with pytest.raises(ValueError):
        am.map_array(np.array([[1, 2], [3, 4]]))


def test_snowflake_ids():
    # Brightway node IDs are 64-bit snowflake integers
    source = np.array(
        [376632200193376256, 376632407157112838, 376619747569041408, 376632200193376256],
        dtype=np.int64,
    )
    am = ArrayMapper(array=source)
    given = np.array(
        [376632407157112838, 376619747569041408, 376632200193376257, 376632200193376256]
    )
    assert np.array_equal(am.map_array(given), [2, 0, -1, 1])
    assert am.max_value == 376632407157112838
    assert am.max_index == 2
    assert len(am) == 3


def test_int64_extremes():
    max_int = np.iinfo(np.int64).max
    am = ArrayMapper(array=np.array([0, max_int - 1, max_int], dtype=np.int64))
    given = np.array([max_int, 0, max_int - 1, max_int - 2, 1], dtype=np.int64)
    assert np.array_equal(am.map_array(given), [2, 0, 1, -1, -1])


def test_values_beyond_float_precision():
    # 2**53 + 1 can't be represented as a float64; make sure nothing goes via float
    am = ArrayMapper(array=np.array([2**53, 2**53 + 1, 2**53 + 3], dtype=np.int64))
    given = np.array([2**53 + 1, 2**53, 2**53 + 2, 2**53 + 3], dtype=np.int64)
    assert np.array_equal(am.map_array(given), [1, 0, -1, 2])


def test_zero_is_a_valid_value():
    am = ArrayMapper(array=np.array([0, 7]))
    assert np.array_equal(am.map_array(np.array([7, 0, 3])), [1, 0, -1])


def test_unsorted_input_with_duplicates_uses_sorted_order():
    am = ArrayMapper(array=np.array([50, 10, 30, 10, 50, 20]))
    assert np.array_equal(am.array, [10, 20, 30, 50])
    assert np.array_equal(am.map_array(np.array([10, 20, 30, 50])), [0, 1, 2, 3])


@pytest.mark.parametrize(
    "dtype", [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]
)
def test_integer_dtypes(dtype):
    source = np.array([5, 1, 9, 1], dtype=dtype)
    am = ArrayMapper(array=source)
    result = am.map_array(np.array([9, 2, 1, 5], dtype=dtype))
    assert result.dtype == np.int64
    assert np.array_equal(result, [2, -1, 0, 1])


@pytest.mark.parametrize(
    "source_dtype,lookup_dtype",
    [(np.int64, np.int32), (np.int32, np.int64), (np.uint64, np.int64), (np.int64, np.uint64)],
)
def test_mixed_dtypes(source_dtype, lookup_dtype):
    am = ArrayMapper(array=np.array([3, 1, 2], dtype=source_dtype))
    result = am.map_array(np.array([2, 4, 3, 1], dtype=lookup_dtype))
    assert np.array_equal(result, [1, -1, 2, 0])


def test_unsigned_lookup_missing_values_are_negative_one():
    # -1 must survive even when the lookup dtype can't represent it
    am = ArrayMapper(array=np.array([1, 2], dtype=np.uint64))
    result = am.map_array(np.array([3, 2], dtype=np.uint8))
    assert result.dtype == np.int64
    assert np.array_equal(result, [-1, 1])


def test_small_lookup_dtype_with_many_mapped_values():
    # Indices can exceed what the lookup dtype can hold
    am = ArrayMapper(array=np.arange(1000, dtype=np.int16))
    result = am.map_array(np.array([999, 500], dtype=np.int16))
    assert np.array_equal(result, [999, 500])


def test_big_endian_input():
    am = ArrayMapper(array=np.array([5, 1, 9], dtype=">i8"))
    assert np.array_equal(am.map_array(np.array([9, 1, 2], dtype=">i8")), [2, 0, -1])
    assert np.array_equal(am.map_array(np.array([9, 1, 2], dtype="<i8")), [2, 0, -1])


def test_non_contiguous_input():
    base = np.arange(30, dtype=np.int64)
    am = ArrayMapper(array=base[::4])  # 0, 4, 8, ...
    assert np.array_equal(am.map_array(base[::2][:6]), [0, -1, 1, -1, 2, -1])


def test_map_array_returns_new_array_and_leaves_input_untouched():
    inpt = np.array([3, 1, 2])
    am = ArrayMapper(array=inpt)
    lookup = np.array([1, 2, 3])
    result = am.map_array(lookup)
    assert np.array_equal(lookup, [1, 2, 3])
    assert np.array_equal(inpt, [3, 1, 2])
    assert not np.shares_memory(result, lookup)


def test_empty_lookup_returns_empty_int64():
    am = ArrayMapper(array=np.array([1, 2]))
    result = am.map_array(np.array([], dtype=np.int32))
    assert result.shape == (0,)
    assert result.dtype == np.int64


def test_empty_mapper_with_empty_lookup():
    am = ArrayMapper(array=np.array([], dtype=int), empty_ok=True)
    result = am.map_array(np.array([], dtype=int))
    assert result.shape == (0,)
    assert am.to_dict() == {}
    assert am.reverse_dict() == {}
    assert len(am) == 0


def test_repeated_mapping_is_stable():
    am = ArrayMapper(array=np.array([4, 8, 15]))
    lookup = np.array([15, 16, 4])
    first = am.map_array(lookup)
    for _ in range(3):
        assert np.array_equal(am.map_array(lookup), first)


@pytest.mark.parametrize("size", [10, 1_000, 150_000])
def test_matches_reference_random(size):
    # 150_000 exceeds the threshold for the ``pandas.unique`` code path
    rng = np.random.default_rng(size)
    pool = rng.integers(0, np.iinfo(np.int64).max, size=max(size // 10, 2), dtype=np.int64)
    source = rng.choice(pool, size=size)
    lookup = np.concatenate([rng.choice(pool, size=size), rng.integers(0, 2**62, size=size // 2)])
    rng.shuffle(lookup)
    am = ArrayMapper(array=source)
    assert np.array_equal(am.array, np.unique(source))
    assert np.array_equal(am.map_array(lookup), reference_mapping(source, lookup))


def test_large_integer_array_pandas_fallback_maps_correctly(monkeypatch):
    inpt = np.tile(np.array([5, 2, 7, 2, 5], dtype=np.int64), 25_000)

    def raise_value_error(_):
        raise ValueError("boom")

    monkeypatch.setattr(array_mapper_module.pd, "unique", raise_value_error)

    am = ArrayMapper(array=inpt)
    assert np.array_equal(am.map_array(np.array([7, 5, 2, 3])), [2, 1, 0, -1])
