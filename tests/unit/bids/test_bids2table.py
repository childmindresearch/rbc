"""Unit tests for bids2table helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rbc.bids import get_extra_entity, load_table

if TYPE_CHECKING:
    from pathlib import Path


class TestLoadBidsTable:
    """Testing suite for bids2table.load_table."""

    @pytest.fixture
    def test_table(self) -> pa.Table:
        """Create Arrow table for testing."""
        return pa.table(
            {
                "sub": ["sub-01", "sub-01", "sub-02"],
                "ses": ["ses-01", "ses-02", "ses-01"],
            }
        )

    def test_load_existing_index(self, tmp_path: Path, test_table: pa.Table) -> None:
        """Test loading from existing parquet file."""
        index_path = tmp_path / "index.parquet"
        pq.write_table(test_table, index_path)
        result = load_table(dataset_dirs=tmp_path, index_fpath=index_path)
        assert isinstance(result, pl.DataFrame)

    def test_load_no_existing_index(self, tmp_path: Path) -> None:
        """Testing indexing if existing index does not exist."""
        index_fpath = tmp_path / "index.parquet"
        with pytest.raises(FileNotFoundError):
            load_table(dataset_dirs=tmp_path, index_fpath=index_fpath)

    def test_load_without_index(self, tmp_path: Path, test_table: pa.Table) -> None:
        """Test indexing without passing an index."""
        with (
            patch("rbc.bids.query.b2t.batch_index_dataset") as mock_batch,
            patch("rbc.bids.query.b2t.find_bids_datasets") as mock_find,
        ):
            mock_find.return_value = [tmp_path]
            mock_batch.return_value = [test_table]
            result = load_table(dataset_dirs=tmp_path)
            mock_find.assert_called_once()
            mock_batch.assert_called_once()
            assert isinstance(result, pl.DataFrame)
            assert result.shape == (3, 2)

    def test_load_multiple_dirs(self, tmp_path: Path, test_table: pa.Table) -> None:
        """Test indexing multiple input directories."""
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        with (
            patch("rbc.bids.query.b2t.batch_index_dataset") as mock_batch,
            patch("rbc.bids.query.b2t.find_bids_datasets") as mock_find,
        ):
            mock_find.side_effect = lambda d: [d]
            mock_batch.return_value = [test_table, test_table]
            result = load_table(dataset_dirs=[dir_a, dir_b])
            assert mock_find.call_count == 2
            mock_batch.assert_called_once_with(
                [dir_a, dir_b], max_workers=0, show_progress=False
            )
            assert isinstance(result, pl.DataFrame)
            assert result.shape == (6, 2)

    def test_no_datasets(self, tmp_path: Path) -> None:
        """Test ValueError raised if no datasets are found."""
        with pytest.raises(ValueError, match="No datasets found"):
            load_table(dataset_dirs=tmp_path)


class TestGetExtraEntity:
    """Testing suite for bids2table.get_extra_entity."""

    @pytest.fixture
    def test_table(self) -> pl.DataFrame:
        """DataFrame for testing extra_entities."""
        return pl.DataFrame(
            {
                "subject": ["sub-01", "sub-02"],
                "extra_entities": [
                    [
                        {"key": "foo", "value": "bar"},
                        {"key": "acq", "value": "multiband"},
                    ],
                    [{"key": "foo", "value": "bar"}],
                ],
            },
            schema={
                "subject": pl.String,
                "extra_entities": pl.Map(pl.String, pl.String),
            },
        )

    def test_key_exists(self, test_table: pl.DataFrame) -> None:
        """Test existing key returns value."""
        result = test_table.with_columns(foo=get_extra_entity("foo"))
        assert result["foo"].to_list() == ["bar", "bar"]

    def test_missing_row_return_none(self, test_table: pl.DataFrame) -> None:
        """Test None is returned if entity missing."""
        result = test_table.with_columns(acq=get_extra_entity("acq"))
        assert result["acq"].to_list() == ["multiband", None]

    def test_non_existent_key(self, test_table: pl.DataFrame) -> None:
        """Test None is returned for all rows if key is non-existent."""
        result = test_table.with_columns(missing=get_extra_entity("missing"))
        assert result["missing"].to_list() == [None, None]
