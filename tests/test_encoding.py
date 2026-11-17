from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from emdata.errors import SchemaError
from emdata.io import (
    Categorical,
    ColumnValues,
    Encoding,
    column_length,
    concat_values,
    encoding_for,
    encoding_of,
    read_attrs,
    read_column,
    write_column,
)


@pytest.fixture
def h5(tmp_path: Path) -> Iterator[h5py.File]:
    with h5py.File(tmp_path / "columns.h5", "w") as f:
        yield f


EXAMPLES: dict[Encoding, ColumnValues] = {
    Encoding.ARRAY: np.array([1.5, np.nan, -2.0, 4.0, 0.0]),
    Encoding.STRING_ARRAY: np.array(["a.mrcs", "b.mrcs", "Å", "", "c"], dtype=object),
    Encoding.CATEGORICAL: Categorical.from_values(["x", "y", None, "x", "z"]),
    Encoding.NULLABLE_INTEGER: np.ma.MaskedArray(
        np.array([256, 0, 3, 7, 9]), mask=[False, True, False, False, False]
    ),
    Encoding.NULLABLE_BOOLEAN: np.ma.MaskedArray(
        np.array([True, False, True, False, True]),
        mask=[False, False, True, False, False],
    ),
    Encoding.NULLABLE_STRING_ARRAY: np.ma.MaskedArray(
        np.array(["p", "q", "r", "s", "t"], dtype=object),
        mask=[True, False, False, False, True],
    ),
}


def assert_same(actual: ColumnValues, expected: ColumnValues) -> None:
    assert type(actual) is type(expected)
    if isinstance(expected, Categorical):
        assert actual == expected
    elif isinstance(expected, np.ma.MaskedArray):
        assert isinstance(actual, np.ma.MaskedArray)
        np.testing.assert_array_equal(
            np.ma.getmaskarray(actual), np.ma.getmaskarray(expected)
        )
        np.testing.assert_array_equal(actual.compressed(), expected.compressed())
    else:
        assert isinstance(actual, np.ndarray)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)


def take(values: ColumnValues, rows: Any) -> ColumnValues:
    if isinstance(values, Categorical):
        return Categorical(values.codes[rows], values.categories, values.ordered)
    selected: ColumnValues = values[rows]
    return selected


@pytest.mark.parametrize("encoding", list(Encoding))
def test_round_trip(h5: h5py.File, encoding: Encoding) -> None:
    values = EXAMPLES[encoding]
    assert encoding_for(values) is encoding
    node = write_column(h5, "col", values)
    assert encoding_of(node) is encoding
    assert column_length(node) == 5
    assert_same(read_column(h5["col"]), values)


@pytest.mark.parametrize("encoding", list(Encoding))
def test_row_selection_per_encoding(h5: h5py.File, encoding: Encoding) -> None:
    values, rows = EXAMPLES[encoding], np.array([4, 0, 0, 2])
    write_column(h5, "col", values)
    assert_same(read_column(h5["col"], rows), take(values, rows))


@pytest.mark.parametrize(
    "rows",
    [
        slice(1, 4),
        np.array([4, 0, 0, 2]),
        [-1, 1],
        np.array([True, False, True, False, False]),
        np.array([], dtype=int),
    ],
    ids=["slice", "unsorted-repeats", "negative", "mask", "empty"],
)
def test_row_selection_kinds(h5: h5py.File, rows: Any) -> None:
    values = EXAMPLES[Encoding.CATEGORICAL]  # codes plus categories: the hardest case
    write_column(h5, "col", values)
    assert_same(read_column(h5["col"], rows), take(values, rows))


def test_sparse_selection_of_large_rows_reads_only_those_rows(
    h5: h5py.File, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("emdata.io.encoding._SPAN_BYTES", 0)
    images = np.arange(10 * 4 * 4, dtype=np.float32).reshape(10, 4, 4)
    write_column(h5, "image", images)
    np.testing.assert_array_equal(
        read_column(h5["image"], [9, 0, 9]), images[[9, 0, 9]]
    )


@pytest.mark.parametrize("rows", [[5], [-6], np.ones(4, dtype=bool), np.array([0.5])])
def test_bad_row_selection(h5: h5py.File, rows: Any) -> None:
    write_column(h5, "col", np.arange(5))
    with pytest.raises(IndexError):
        read_column(h5["col"], rows)


def test_multidimensional_array(h5: h5py.File) -> None:
    images = np.random.default_rng(0).normal(size=(3, 8, 8)).astype(np.float16)
    write_column(h5, "image", images, dataset_options={"chunks": (1, 8, 8)})
    assert h5["image"].chunks == (1, 8, 8)
    assert_same(read_column(h5["image"]), images)
    assert column_length(h5["image"]) == 3


def test_unicode_numpy_strings_are_stored_as_variable_length(h5: h5py.File) -> None:
    write_column(h5, "col", np.array(["ab", "c"]))
    assert h5py.check_string_dtype(h5["col"].dtype).length is None
    assert_same(read_column(h5["col"]), np.array(["ab", "c"], dtype=object))


def test_extra_attrs_and_compression(h5: h5py.File) -> None:
    write_column(
        h5,
        "x",
        np.ma.MaskedArray(np.arange(100), mask=np.arange(100) % 7 == 0),
        attrs={"units": "pixel", "description": "Column coordinate."},
        dataset_options={"compression": "gzip", "compression_opts": 4},
    )
    attrs = read_attrs(h5["x"])
    assert attrs["units"] == "pixel"
    assert attrs["encoding-type"] == "nullable-integer"
    assert h5["x/values"].compression == "gzip"
    assert h5["x/mask"].compression == "gzip"


def test_empty_columns(h5: h5py.File) -> None:
    empty: dict[str, ColumnValues] = {
        "num": np.empty(0),
        "str": np.empty(0, dtype=object),
        "cat": Categorical.from_values([]),
        "nint": np.ma.MaskedArray(np.empty(0, dtype=np.int64)),
    }
    for name, values in empty.items():
        write_column(h5, name, values)
        assert column_length(h5[name]) == 0
        assert_same(read_column(h5[name]), values)


def test_unmasked_nullable_column_has_full_mask(h5: h5py.File) -> None:
    write_column(h5, "col", np.ma.MaskedArray(np.arange(3)))
    np.testing.assert_array_equal(h5["col/mask"][()], [False, False, False])


# ---------------------------------------------------------------------------
# Categorical
# ---------------------------------------------------------------------------


def test_categorical_from_values() -> None:
    cat = Categorical.from_values(["b", None, "a", "b"])
    np.testing.assert_array_equal(cat.categories, np.array(["a", "b"], dtype=object))
    np.testing.assert_array_equal(cat.codes, [1, -1, 0, 1])
    assert cat.codes.dtype == np.int8
    assert list(cat.to_values()) == ["b", None, "a", "b"]
    assert len(cat) == 4


def test_categorical_explicit_categories_and_order() -> None:
    cat = Categorical.from_values([2, 1], categories=[1, 2, 3], ordered=True)
    np.testing.assert_array_equal(cat.codes, [1, 0])
    assert cat.ordered
    with pytest.raises(SchemaError, match="not a category"):
        Categorical.from_values(["z"], categories=["a"])


def test_categorical_code_dtype_grows() -> None:
    cat = Categorical.from_values([f"c{i}" for i in range(300)])
    assert cat.codes.dtype == np.int16


@pytest.mark.parametrize(
    ("codes", "categories", "message"),
    [
        (np.array([0.0]), ["a"], "signed integers"),
        (np.array([0], dtype=np.uint8), ["a"], "signed integers"),
        (np.array([0, 2]), ["a", "b"], r"\[-1, len"),
        (np.array([-2]), ["a"], r"\[-1, len"),
        (np.array([0]), ["a", "a"], "unique"),
    ],
)
def test_categorical_validation(codes: Any, categories: Any, message: str) -> None:
    with pytest.raises(SchemaError, match=message):
        Categorical(codes, np.asarray(categories))


# ---------------------------------------------------------------------------
# Unsupported values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "message"),
    [
        (np.ma.MaskedArray([1.0, 2.0], mask=[True, False]), "use NaN"),
        (np.array(["2026-11-14"], dtype="datetime64[D]"), "unsupported column dtype"),
        (np.array([1, "a"], dtype=object), "only str"),
    ],
)
def test_unsupported_values(h5: h5py.File, values: Any, message: str) -> None:
    with pytest.raises(SchemaError, match=message):
        write_column(h5, "col", values)


def test_nullable_columns_must_be_1d(h5: h5py.File) -> None:
    with pytest.raises(SchemaError, match="1D"):
        write_column(h5, "col", np.ma.MaskedArray(np.zeros((2, 2), dtype=int)))


def test_missing_or_unknown_encoding(h5: h5py.File) -> None:
    h5.create_dataset("plain", data=[1, 2])
    with pytest.raises(SchemaError, match="no encoding-type"):
        read_column(h5["plain"])
    h5["plain"].attrs["encoding-type"] = "csr_matrix"
    with pytest.raises(SchemaError, match="unsupported encoding 'csr_matrix'"):
        read_column(h5["plain"])


# ---------------------------------------------------------------------------
# AnnData compatibility, both directions
# ---------------------------------------------------------------------------

anndata_io = pytest.importorskip("anndata.io")
pd = pytest.importorskip("pandas")


def as_list(values: Any) -> list[Any]:
    """Values as a list with None where missing, for any of the in-memory types."""
    if isinstance(values, Categorical):
        return list(values.to_values())
    if isinstance(values, np.ma.MaskedArray):
        mask = np.ma.getmaskarray(values)
        return [
            None if m else v for v, m in zip(values.data.tolist(), mask, strict=True)
        ]
    return [None if pd.isna(v) else v for v in list(values)]


@pytest.mark.parametrize("encoding", list(Encoding))
def test_anndata_reads_emdata_columns(h5: h5py.File, encoding: Encoding) -> None:
    values = EXAMPLES[encoding]
    write_column(h5, "col", values)
    read = anndata_io.read_elem(h5["col"])
    if encoding is Encoding.CATEGORICAL:
        assert isinstance(read, pd.Categorical)
    assert as_list(read) == as_list(values)


ANNDATA_VALUES: dict[str, Any] = {
    "array": np.array([1, 2, 3]),
    "string-array": np.array(["a", "b"], dtype=object),
    "categorical": pd.Categorical(["x", None, "y"], ordered=True),
    "nullable-integer": pd.array([1, None, 3], dtype="Int64"),
    "nullable-boolean": pd.array([True, None], dtype="boolean"),
    "nullable-string-array": pd.array(["a", None], dtype="string"),
}


@pytest.mark.filterwarnings("ignore:The 'future.infer_string' option is deprecated")
@pytest.mark.parametrize("name", list(ANNDATA_VALUES))
def test_emdata_reads_anndata_columns(h5: h5py.File, name: str) -> None:
    values = ANNDATA_VALUES[name]
    anndata_io.write_elem(h5, "col", values)
    assert encoding_of(h5["col"]) is Encoding(name)
    read = read_column(h5["col"])
    assert as_list(read) == as_list(values)
    if isinstance(read, Categorical):
        assert read.ordered


def test_categorical_take_matches_numpy_signature() -> None:
    cat = Categorical.from_values(["a", "b", None, "a"])
    assert list(cat.take([3, 2, 1], axis=0).to_values()) == ["a", None, "b"]


def test_concat_values() -> None:
    a = Categorical.from_values(["x", "y"])
    b = Categorical.from_values([None, "z"])
    merged = concat_values([a, b])
    assert isinstance(merged, Categorical)
    assert list(merged.to_values()) == ["x", "y", None, "z"]
    masked = concat_values([np.arange(2), np.ma.MaskedArray([5], mask=[True])])
    assert isinstance(masked, np.ma.MaskedArray)
    assert np.ma.getmaskarray(masked).tolist() == [False, False, True]
    with pytest.raises(SchemaError, match="other values"):
        concat_values([a, np.arange(2)])
    with pytest.raises(SchemaError, match="ordered"):
        concat_values([Categorical.from_values(["x"], ordered=True), a])
