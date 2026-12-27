# SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
# SPDX-License-Identifier: GPL-3.0-or-later

import json
from zipfile import ZipFile

import pytest

import moeabench as mb


def test_invalid_save_mode_leaves_existing_archive_untouched(tmp_path):
    exp = mb.experiment()
    path = tmp_path / 'study.zip'
    exp.save(path)
    original = path.read_bytes()

    with pytest.raises(ValueError, match='Invalid persistence mode'):
        exp.save(path, mode='typo')

    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_invalid_load_mode_fails_before_accessing_archive(tmp_path):
    exp = mb.experiment()
    exp.name = 'receiver'

    with pytest.raises(ValueError, match='Invalid persistence mode'):
        exp.load(tmp_path / 'nonexistent.zip', mode='typo')

    assert exp.name == 'receiver'


def test_manifest_labels_timestamp_as_export_date(tmp_path):
    exp = mb.experiment()
    path = exp.save(tmp_path / 'study.zip', mode='config')

    with ZipFile(path) as archive:
        timestamp = json.loads(archive.read('metadata.json'))['provenance']['timestamp_utc']
        manifest = archive.read('README.md').decode('utf-8')

    assert f'- **Export Date**: {timestamp}' in manifest.splitlines()
    assert '**Execution Date**' not in manifest