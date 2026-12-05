"""The optional Pyannote worker owns its local model resources."""

from noScribe.plugins.local_pyannote import worker


def test_bundled_pipeline_folder_reaches_pyannote():
    with worker.impres.as_file(worker.impres.files(worker.__package__) / "model") as path:
        assert (path / "config.yaml").is_file()
