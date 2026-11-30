"""The NeMo server on the load path: built from NEMO_REPO, loaded onto the node, named for the deploy."""

from __future__ import annotations

import pytest

from harness import builders, images
from harness.config import Settings
from harness.shell import HarnessError

NEMO = "localhost/nemo-guardrails-server:dev"


def _record_builds(monkeypatch):
    """Record the reference of every image the load path builds, without running the engine."""
    built: list[str] = []
    monkeypatch.setattr(builders.ImageBuilder, "build", lambda self: built.append(self.reference))
    return built


def test_the_load_path_builds_the_nemo_image_under_the_name_the_deploy_uses(monkeypatch, tmp_path):
    built = _record_builds(monkeypatch)
    settings = Settings(
        images_env_file=str(tmp_path / "images.env"),
        nemo_repo=str(tmp_path),
        nemo_img=NEMO,
    )
    images.build_load_path_images(settings)
    assert built[-1] == NEMO


def test_the_load_path_refuses_a_nemo_checkout_without_an_image_name(monkeypatch, tmp_path):
    built = _record_builds(monkeypatch)
    settings = Settings(images_env_file=str(tmp_path / "images.env"), nemo_repo=str(tmp_path))
    with pytest.raises(HarnessError, match="NEMO_IMG"):
        images.build_load_path_images(settings)
    assert built == []


@pytest.mark.parametrize("image", ["localhost/nemo-guardrails-server", "localhost/nemo-guardrails-server:latest"])
def test_the_load_path_refuses_a_nemo_image_kubernetes_would_pull(monkeypatch, tmp_path, image):
    built = _record_builds(monkeypatch)
    record = tmp_path / "images.env"
    record.write_text("WORKLOAD_IMG=localhost/trustyai-service-operator:dev\n")
    settings = Settings(images_env_file=str(record), nemo_repo=str(tmp_path), nemo_img=image)
    with pytest.raises(HarnessError, match="no tag other than latest"):
        images.build_load_path_images(settings)
    # refused before anything is built, and the record the last load wrote is still there
    assert built == []
    assert record.exists()


def test_a_pinned_reference_is_a_digest_or_a_tag_other_than_latest():
    assert builders.pinned_reference("localhost:5005/nemo-guardrails-server:dev")
    assert builders.pinned_reference("quay.io/me/nemo@sha256:" + "a" * 64)
    assert not builders.pinned_reference("localhost:5005/nemo-guardrails-server")
    assert not builders.pinned_reference("localhost/nemo-guardrails-server:latest")


def test_the_load_path_builds_no_nemo_image_without_its_checkout(monkeypatch, tmp_path):
    built = _record_builds(monkeypatch)
    images.build_load_path_images(Settings(images_env_file=str(tmp_path / "images.env")))
    assert NEMO not in built


def test_a_named_nemo_image_is_one_the_load_path_puts_on_the_node():
    assert ("NeMo Guardrails server", NEMO) in images.named_images(Settings(nemo_img=NEMO))
    assert not any(label == "NeMo Guardrails server" for label, _ in images.named_images(Settings()))
