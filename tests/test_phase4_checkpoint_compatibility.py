"""A style-only runner correction must preserve signed checkpoint validation."""

import hashlib
from pathlib import Path

import pytest

from flight_delay.experiments import phase4_final
from flight_delay.experiments.phase4_checkpoint import COMPATIBLE, compatible_store
from flight_delay.experiments.results import ResultStore


def test_callback_rewrite_is_exactly_the_recorded_style_only_change():
    source = Path(phase4_final.__file__).read_bytes().replace(b"\r\n", b"\n")
    prior = source.decode().replace(
        "            def get_sha():\n                return mlp.state_sha(estimator)\n",
        "            get_sha = lambda: mlp.state_sha(estimator)\n",
    ).replace(
        '\n            def predict(X):\n                return mlp.predict(estimator, X, inputs.mlp["batch_size"], device)\n',
        '            predict = lambda X: mlp.predict(estimator, X, inputs.mlp["batch_size"], device)\n',
    ).replace(
        "            def get_sha():\n                return booster_hash(estimator)\n",
        "            get_sha = lambda: booster_hash(estimator)\n",
    )
    assert hashlib.sha256(prior.encode()).hexdigest() == (
        "d6f44b986ac9c93efb36f69ceaecb02c99ed8435f55691aa3cee13166fead695"
    )
    aliases = COMPATIBLE[hashlib.sha256(source).hexdigest()]
    assert aliases[:2] == (
        hashlib.sha256(prior.encode()).hexdigest(),
        hashlib.sha256(prior.replace("\n", "\r\n").encode()).hexdigest(),
    )


@pytest.mark.parametrize("alias_index", [0, 1, 2])
def test_style_alias_retains_artifact_checks_and_rejects_other_source_edits(tmp_path, alias_index):
    source = Path(phase4_final.__file__)
    checksum = hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    old = {"code_sha256": COMPATIBLE[checksum][alias_index], "protocol": {"epochs": 1}}
    current = old | {"code_sha256": checksum}
    original = ResultStore(tmp_path / "runs", old, resume=True)
    artifact = original.root / "model.txt"
    artifact.write_text("frozen weights", encoding="utf-8")
    original.save("fit", {"model_hash": "example"}, (artifact,))
    recovered = compatible_store(tmp_path / "runs", current, source)
    assert recovered.signature == original.signature
    assert recovered.load("fit")["model_hash"] == "example"
    changed_source = tmp_path / source.name
    changed_source.write_bytes(source.read_bytes() + b"\n# a future edit\n")
    changed = compatible_store(tmp_path / "runs", current, changed_source)
    assert changed.signature != original.signature and changed.load("fit") is None
    artifact.write_text("tampered weights", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupted checkpoint artifact"):
        recovered.load("fit")


def test_ambiguous_compatible_contexts_fail_instead_of_selecting_one(tmp_path):
    source = Path(phase4_final.__file__)
    checksum = hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    for alias in COMPATIBLE[checksum][:2]:
        ResultStore(tmp_path, {"code_sha256": alias}, resume=True)
    with pytest.raises(ValueError, match="Multiple compatible"):
        compatible_store(tmp_path, {"code_sha256": checksum}, source)
