"""The image builders: one class per image, and the pipeline that runs them."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness import builders, engine
from harness.builders import (
    AdapterImage,
    EvalHubImage,
    ImageBuilder,
    ImagePipeline,
    LmesJobImage,
    ModuleOperatorImage,
    WorkloadOperatorImage,
)
from harness.config import Settings
from harness.shell import HarnessError


def operator_checkout(tmp_path: Path) -> Path:
    """A directory that looks like a modular trustyai-service-operator checkout."""
    (tmp_path / "trustyai-operator-module").mkdir()
    (tmp_path / "Dockerfile").write_text("FROM scratch\n")
    (tmp_path / "trustyai-operator-module" / "Dockerfile").write_text("FROM scratch\n")
    (tmp_path / "config" / "default").mkdir(parents=True)
    (tmp_path / "config" / "default" / "kustomization.yaml").write_text("resources: []\n")
    return tmp_path


def capture_builds(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """The calls the builders make to the engine, instead of running a build."""
    calls: list[tuple] = []

    def fake(settings: Settings, image: str, context: Path, containerfile: Path, *args: str) -> None:
        calls.append((image, Path(context), Path(containerfile), args))

    monkeypatch.setattr(engine, "build", fake)
    return calls


def test_every_image_takes_the_reference_its_setting_names(tmp_path):
    settings = Settings(operator_repo=str(operator_checkout(tmp_path)))
    assert WorkloadOperatorImage(settings).reference == settings.workload_img
    assert ModuleOperatorImage(settings).reference == settings.module_img
    named = AdapterImage(settings, "atif", "localhost:5005/evalhub/community-atif:dev")
    assert named.reference == "localhost:5005/evalhub/community-atif:dev"


def test_a_pipeline_builds_in_order_and_returns_itself(tmp_path, monkeypatch):
    """A command chains the stages, so each one hands the same pipeline back."""
    built: list[str] = []
    monkeypatch.setattr(ImageBuilder, "build", lambda self: built.append(self.label))
    settings = Settings(operator_repo=str(operator_checkout(tmp_path)))
    pipeline = ImagePipeline([WorkloadOperatorImage(settings), ModuleOperatorImage(settings)])
    assert pipeline.build() is pipeline
    assert built == ["workload operator", "module operator"]


def test_build_and_push_delivers_each_image_before_the_next(tmp_path, monkeypatch):
    """A run that drops each local copy must never hold two images at once."""
    events: list[str] = []
    monkeypatch.setattr(ImageBuilder, "build", lambda self: events.append(f"build {self.label}"))
    monkeypatch.setattr(
        ImageBuilder,
        "push",
        lambda self, discard=False: events.append(f"push {self.label} discard={discard}"),
    )
    settings = Settings(operator_repo=str(operator_checkout(tmp_path)))
    pipeline = ImagePipeline([WorkloadOperatorImage(settings), ModuleOperatorImage(settings)])
    assert pipeline.build_and_push(discard=True) is pipeline
    assert events == [
        "build workload operator",
        "push workload operator discard=True",
        "build module operator",
        "push module operator discard=True",
    ]


def test_the_pipeline_records_only_the_images_that_have_a_variable(tmp_path):
    """An adapter outside the recorded set is built and pushed, but the checks never read it."""
    settings = Settings(operator_repo=str(operator_checkout(tmp_path)))
    pipeline = ImagePipeline(
        [
            WorkloadOperatorImage(settings, "localhost:5005/trustyai-service-operator:dev"),
            AdapterImage(settings, "ragas", "localhost:5005/evalhub/community-ragas:dev"),
            AdapterImage(settings, "atif", "localhost:5005/evalhub/community-atif:dev"),
            AdapterImage(settings, "mteb", "localhost:5005/evalhub/community-mteb:dev"),
            AdapterImage(settings, "promptfoo", "localhost:5005/evalhub/community-promptfoo:dev"),
            AdapterImage(settings, "pyrit", "localhost:5005/evalhub/community-pyrit:dev"),
        ]
    )
    assert pipeline.record() == {
        "WORKLOAD_IMG": "localhost:5005/trustyai-service-operator:dev",
        "ATIF_IMG": "localhost:5005/evalhub/community-atif:dev",
        "MTEB_IMG": "localhost:5005/evalhub/community-mteb:dev",
        "PROMPTFOO_IMG": "localhost:5005/evalhub/community-promptfoo:dev",
        "PYRIT_IMG": "localhost:5005/evalhub/community-pyrit:dev",
    }


def test_a_skipped_build_stops_when_an_image_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "image_present", lambda settings, image: False)
    settings = Settings(operator_repo=str(operator_checkout(tmp_path)))
    with pytest.raises(HarnessError, match="SKIP_BUILD is set but"):
        ImagePipeline([WorkloadOperatorImage(settings)]).require_present()


def test_the_workload_operator_builds_from_the_checkout_root(tmp_path, monkeypatch):
    repo = operator_checkout(tmp_path)
    calls = capture_builds(monkeypatch)
    settings = Settings(operator_repo=str(repo))

    WorkloadOperatorImage(settings).build()

    assert calls == [
        (
            settings.workload_img,
            repo,
            repo / "Dockerfile",
            ("--build-arg", f"CI_CONTAINER_VERSION={settings.tag}"),
        )
    ]


def test_the_module_operator_builds_from_the_module_tree(tmp_path, monkeypatch):
    repo = operator_checkout(tmp_path)
    calls = capture_builds(monkeypatch)
    settings = Settings(operator_repo=str(repo))

    ModuleOperatorImage(settings).build()

    module = repo / "trustyai-operator-module"
    assert calls == [
        (
            settings.module_img,
            module,
            module / "Dockerfile",
            ("--build-arg", f"VERSION={settings.tag}"),
        )
    ]


def test_an_adapter_builds_from_its_contrib_directory(tmp_path, monkeypatch):
    repo = tmp_path / "eval-hub-contrib"
    (repo / "adapters" / "ragas").mkdir(parents=True)
    (repo / "adapters" / "ragas" / "Containerfile").write_text("FROM scratch\n")
    calls = capture_builds(monkeypatch)
    settings = Settings(evalhub_contrib_repo=str(repo))

    AdapterImage(settings, "ragas", "localhost:5005/evalhub/community-ragas:dev").build()

    context = repo / "adapters" / "ragas"
    assert calls == [("localhost:5005/evalhub/community-ragas:dev", context, context / "Containerfile", ())]


@pytest.mark.parametrize(
    ("adapter", "base_image", "expected"),
    [
        ("toolbench-server", "", ("--build-arg", "FETCH_FULL_CACHE=0")),
        ("promptfoo", "quay.io/example/base:dev", ("--build-arg", "BASE_IMAGE=quay.io/example/base:dev")),
        ("promptfoo", "", ()),
    ],
)
def test_adapter_build_arguments_follow_the_adapter(tmp_path, adapter, base_image, expected):
    settings = Settings(base_image=base_image)
    assert AdapterImage(settings, adapter, "localhost:5005/evalhub/community-adapter:dev").build_args() == expected


def test_a_contrib_checkout_without_the_adapter_is_refused(tmp_path):
    repo = tmp_path / "eval-hub-contrib"
    repo.mkdir()
    settings = Settings(evalhub_contrib_repo=str(repo))
    with pytest.raises(HarnessError, match="missing .*Containerfile; set EVALHUB_CONTRIB_REPO"):
        AdapterImage(settings, "ragas", "localhost:5005/evalhub/community-ragas:dev").checkout()


def test_the_evalhub_image_builds_from_its_containerfile(tmp_path, monkeypatch):
    repo = tmp_path / "eval-hub"
    repo.mkdir()
    (repo / "Containerfile").write_text("FROM scratch\n")
    calls = capture_builds(monkeypatch)
    settings = Settings(evalhub_repo=str(repo))

    EvalHubImage(settings, "localhost:5005/evalhub/evalhub:dev").build()

    image, context, containerfile, args = calls[0]
    assert (image, context, containerfile) == ("localhost:5005/evalhub/evalhub:dev", repo, repo / "Containerfile")
    assert "BUILD_NUMBER=k8s-tests" in args
    assert not any(argument.startswith("GIT_HASH=") for argument in args)


def test_the_lmes_image_builds_for_the_target_architecture(tmp_path, monkeypatch):
    repo = tmp_path / "lm-evaluation-harness"
    repo.mkdir()
    (repo / builders.LMES_DOCKERFILE).write_text("FROM scratch\n")
    monkeypatch.setattr(engine, "platform", lambda settings: "linux/arm64")
    calls = capture_builds(monkeypatch)
    settings = Settings(lmes_repo=str(repo))

    LmesJobImage(settings, "localhost:5005/evalhub/community-lmes:dev").build()

    assert calls[0][3] == ("--build-arg", "TARGETARCH=arm64")


def test_a_checkout_that_does_not_exist_is_refused(tmp_path):
    settings = Settings(evalhub_contrib_repo=str(tmp_path / "absent"))
    with pytest.raises(HarnessError, match="does not exist"):
        AdapterImage(settings, "ragas", "localhost:5005/evalhub/community-ragas:dev").checkout()
