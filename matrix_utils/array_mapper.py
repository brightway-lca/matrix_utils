import numpy as np
import pandas as pd

from matrix_utils.errors import EmptyArray


class ArrayMapper:
    """Map an array of integer values to integer indices ascending from 0, and store this mapping for application to other arrays of integers.

    The mapping follows the sorted order of the unique input values, so the smallest value maps to 0, the next smallest to 1, and so on. Values which are not in the mapping are mapped to -1.

    Lookups use a hash table (``pandas.Index.get_indexer``). Brightway IDs are 64-bit snowflake integers (around 4e17), so lookup methods whose cost depends on the size of the values, such as a dense array or a sparse matrix indexed by value, are slower. On ecoinvent-sized indices a hash lookup is also about 5x faster than ``np.searchsorted``.

    .. code-block:: python

        In [1]: from matrix_utils import ArrayMapper
           ...: import numpy as np

        In [2]: am = ArrayMapper(array=np.array([0, 4, 6]))

        In [3]: am.map_array(np.array([6, 6, 3, 0]))
        Out[3]: array([ 2,  2, -1,  0])

    """  # NOQA: E501

    def __init__(self, *, array: np.ndarray, sparse_cutoff: int = 50000, empty_ok: bool = False):
        # ``sparse_cutoff`` is unused and kept only for backwards compatibility.
        self._check_input_array(array)
        array = self._native_byte_order(array)

        # `np.unique` can be very slow on large, unsorted integer arrays.
        # Use hash-based `pandas.unique` first, then sort only the unique values.
        # Fall back to NumPy if anything unexpected occurs.
        if array.shape[0] > 100_000:
            try:
                self.array = np.sort(pd.unique(array))
            except (TypeError, ValueError):
                self.array = np.unique(array)
        else:
            self.array = np.unique(array)

        self.empty_ok = empty_ok

        if self.array.shape == (0,):
            if self.empty_ok:
                self.empty_input = True
                self.max_value = 0
                self.max_index = 0
                self.index = None
                return
            else:
                raise EmptyArray("Empty array can't be used to map values")
        else:
            self.empty_input = False
            self.max_value = self.array[-1]
            self.max_index = len(self.array) - 1

        # ``self.array`` is unique, which ``get_indexer`` requires. The hash table
        # is built lazily by pandas on the first lookup and then cached.
        self.index = pd.Index(self.array)

    def __len__(self):
        return self.array.shape[0]

    def _check_input_array(self, array: np.ndarray) -> None:
        if len(array.shape) != 1:
            raise ValueError("array must be 1-d")
        if array.dtype.kind not in {"i", "u"}:
            raise TypeError(f"array must have an integer dtype, got {array.dtype}")
        if array.shape[0] and array.min() < 0:
            raise ValueError("Array index values must be positive")

    @staticmethod
    def _native_byte_order(array: np.ndarray) -> np.ndarray:
        # pandas hash tables don't accept non-native byte order (e.g. ``>i8``)
        if array.dtype.isnative:
            return array
        return array.astype(array.dtype.newbyteorder("="))

    def map_array(self, array: np.ndarray) -> np.ndarray:
        """Map ``array`` to indices. Returns a new ``int64`` array of the same
        length, with -1 for values not in the mapping."""
        self._check_input_array(array)
        array = self._native_byte_order(array)

        if array.shape == (0,):
            return np.zeros(0, dtype=np.int64)
        elif self.empty_input:
            if self.empty_ok:
                # Return all with missing flag
                return np.full(array.shape, -1, dtype=np.int64)
            else:
                raise EmptyArray("Can't map with empty input array")

        return self.index.get_indexer(array).astype(np.int64, copy=False)

    def to_dict(self) -> dict:
        """Turn the mapping arrays into a Python dict. This is only useful for
        human examination, the normal implementation uses Numpy functions on the
        arrays directly."""
        if self.empty_input:
            return {}
        return {int(x): int(y) for x, y in zip(self.array, self.map_array(self.array))}

    def reverse_dict(self) -> dict:
        return {y: x for x, y in self.to_dict().items()}
