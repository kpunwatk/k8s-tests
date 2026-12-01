"""Checks for the MTEB adapter: a real embedding benchmark, run by the image the run built.

MTEB is the one adapter in the set that brings its own model. A job names a Hugging Face
sentence-transformers model, and the adapter downloads it, fetches the benchmark's dataset
from the Hub and scores the pair locally; the `model.url` the API insists on is never
called. So the section submits one small task from the `mteb_sts` preset - STS12 - and
reads the scores back: those numbers only exist if the model loaded, the dataset arrived
and the harness scored it, which is what distinguishes this adapter from a job that just
reports success.

The section is opt-in and slow: the adapter image is over a gigabyte, and the job needs
egress to the Hub for both the model and the dataset. It is never part of a default run:
`k8s-tests test --section adapters-mteb` runs it alone, into its own report.

`MTEB_IMG` points EvalHub's provider at the image the run built, so the checks exercise
the checkout rather than the operator's pin. `MTEB_MODEL_NAME` picks the embedding model,
defaulting to the small one the adapter's own documentation uses.

There is deliberately no check on a `test` block: MTEB reports hierarchical metric names
(`STS12.test.main_score`), the provider config asks for a flat `main_score`, and EvalHub
matches primary-score metrics by exact name, so it omits the block with a logged warning
rather than scoring against the wrong number. The section asserts the metrics the adapter
really reported instead of the platform's derived field.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from typing import Any

import pytest
from kubernetes import client

from utilities.evalhub import (
    EVALHUB_NAME,
    EVALHUB_SERVICE_PORT,
    api_headers,
    benchmark_result,
    enable_providers,
    evalhub_api_version,
    provider_image,
    providers,
    submit_job,
    wait_for_job,
)
from utilities.portforward import allocate_local_ports, port_forward, release_local_ports

LOGGER = logging.getLogger(__name__)

pytestmark = [pytest.mark.evalhub, pytest.mark.adapters, pytest.mark.mteb]

PROVIDER_NAME = "mteb"
# The preset the provider ships for semantic textual similarity, with one of its tasks
# asked for explicitly: the preset would run eight.
BENCHMARK_ID = "mteb_sts"
TASK = "STS12"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_VAR = "MTEB_MODEL_NAME"
# The API requires a model URL for a job that is not pre-recorded data, and MTEB loads its
# model locally so nothing is served at it. `.invalid` is reserved, so a run that ever did
# call it fails here instead of reaching some other service.
UNUSED_MODEL_URL = "http://mteb.invalid/v1"
# A cold run pulls the adapter image, downloads the embedding model and fetches the
# dataset before the harness starts scoring.
JOB_TIMEOUT = 3600
# A local port base of its own: the session-wide EvalHub forward takes 18001 and the ATIF
# section's takes 18010.
MTEB_FORWARDED_PORT = 18020


def embedding_model() -> str:
    """The Hugging Face model the job asks MTEB to evaluate."""
    return (os.environ.get(EMBEDDING_MODEL_VAR) or "").strip() or DEFAULT_EMBEDDING_MODEL


def job_payload() -> dict[str, Any]:
    """The job body a user would submit for one MTEB task against one embedding model."""
    return {
        "name": f"model-{TASK.lower()}",
        "model": {
            "url": UNUSED_MODEL_URL,
            "name": embedding_model(),
        },
        "benchmarks": [
            {
                "id": BENCHMARK_ID,
                "provider_id": PROVIDER_NAME,
                "parameters": {
                    # Explicit tasks override the benchmark preset, so one task runs.
                    "tasks": [TASK],
                    "languages": ["eng"],
                    "batch_size": 32,
                    "co2_tracker": False,
                    "verbosity": 2,
                },
            }
        ],
    }


def _summary_status(job: dict[str, Any]) -> tuple[str, str]:
    """The job's terminal state and the message the platform recorded with it."""
    status = job.get("status") or {}
    benchmark = (status.get("benchmarks") or [{}])[0]
    message = (status.get("message") or {}).get("message") or benchmark.get("error_message") or ""
    if isinstance(message, dict):
        message = message.get("message") or ""
    return status.get("state", ""), str(message)


@pytest.fixture(scope="module")
def mteb_enabled(
    dynamic_client: Any,
    api_client: client.ApiClient,
    core_client: client.CoreV1Api,
    apps_client: client.AppsV1Api,
    evalhub_instance: dict[str, Any],
    evalhub_instance_namespace: str,
) -> list[str]:
    """Add `mteb` to the instance's providers and wait for the rollout that mounts it.

    The instance's default provider set does not include MTEB, and EvalHub reads its
    provider ConfigMaps only at start-up: the list has to be on the resource before the
    Pod that mounts them is rolled, which is what this waits for.
    """
    return enable_providers(
        dynamic_client,
        apps_client,
        core_client,
        evalhub_api_version(api_client),
        EVALHUB_NAME,
        evalhub_instance_namespace,
        [PROVIDER_NAME],
    )


@pytest.fixture(scope="module")
def mteb_provider_image(core_client: client.CoreV1Api, namespace: str, mteb_enabled: list[str]) -> str | None:
    """Check that the provider will run the image this run built.

    The image cannot be changed on a running cluster: the provider ConfigMaps are rendered
    from the template baked into the module operator image (`config/manifests-template`),
    and the operator re-applies them on every reconcile, so a patch to the ConfigMap is
    reverted. `evalhub-provider-mteb-image` has no `RELATED_IMAGE_*` variable either, so
    the harness fixes the value while it builds that image: passing `--mteb-img` to any
    command that builds and deploys (`up`, `up-registry`) stages a patched copy of the
    template and bakes it in. The section fails here rather than silently exercising the
    operator's pin, whose behaviour is not what the checks assert.

    Returns the image the provider runs - this run's build, or the pin `MTEB_ALLOW_PINNED_IMAGE`
    was set to accept - or None when `MTEB_IMG` is unset and the pin is what is under test.
    """
    image = os.environ.get("MTEB_IMG", "").strip()
    # The operator's own namespace: its ConfigMaps carry the provider label, the copies it
    # makes into the instance namespace do not, and a copy is only ever a copy of these.
    running, config_map = provider_image(core_client, namespace, PROVIDER_NAME)
    if not image:
        LOGGER.warning("MTEB_IMG is unset; the section runs the operator's pinned mteb image %s", running)
        return None
    if running != image and os.environ.get("MTEB_ALLOW_PINNED_IMAGE", "").strip() != "1":
        pytest.fail(
            f"the mteb provider runs {running} ({namespace}/{config_map}), not {image}. "
            "The provider image is baked into the module operator image from "
            "config/manifests-template when that image is built, so it is fixed before the "
            "operator starts and cannot be patched afterwards: pass this image to a command "
            "that builds and deploys (`k8s-tests --mteb-img <image> up`, or `up-registry`) and "
            "run the section against the same value, or set MTEB_ALLOW_PINNED_IMAGE=1 to test "
            "the operator's pin on purpose.",
            pytrace=False,
        )
    LOGGER.info("the mteb provider runs %s (%s/%s)", running, namespace, config_map)
    # What the provider accepted, not what this run asked for: under MTEB_ALLOW_PINNED_IMAGE
    # the two differ, and returning the request would make the API check below compare the
    # pin it serves against an image the section was told to accept instead.
    return running


@pytest.fixture(scope="module")
def evalhub_api_base(
    kube_context: str,
    evalhub_instance_namespace: str,
    mteb_enabled: list[str],
) -> Iterator[str]:
    """The instance's API, forwarded once the section's own rollout has finished.

    The session-wide fixture forwards as soon as the instance is Ready, which is before this
    section adds the provider: the rollout that follows replaces the Pod the forward is
    attached to, and from then on every request through it fails with SSLEOFError. Opening
    the forward after the rollout keeps it attached to the Pod that serves the jobs.
    """
    (local_port,) = allocate_local_ports(MTEB_FORWARDED_PORT)
    try:
        with port_forward(
            context=kube_context,
            namespace=evalhub_instance_namespace,
            target=f"service/{EVALHUB_NAME}",
            local_port=local_port,
            remote_port=EVALHUB_SERVICE_PORT,
            scheme="https",
        ) as base_url:
            yield base_url
    finally:
        release_local_ports(local_port)


@pytest.fixture(scope="module")
def tenant_ready(evalhub_tenant_ca: None) -> None:
    """Provision the tenant for a job: the operator's RBAC, the job-access bindings, the CA.

    Nothing here needs a model credential - MTEB calls no model endpoint - but the job's
    sidecar still reports its results back over TLS, and without the tenant's CA it loses
    them after the adapter has finished.
    """
    return None


@pytest.fixture(scope="module")
def submitted(
    evalhub_api_base: str,
    evalhub_tenant_token: str,
    evalhub_tenant_namespace: str,
    tenant_ready: None,
    mteb_provider_image: str | None,
) -> dict[str, Any]:
    """Submit the section's one job and keep what was sent with the resource."""
    payload = job_payload()
    headers = api_headers(evalhub_tenant_token, evalhub_tenant_namespace)
    job = submit_job(evalhub_api_base, headers, payload)
    return {"job": job, "headers": headers, "payload": payload}


@pytest.fixture(scope="module")
def finished(submitted: dict[str, Any], evalhub_api_base: str) -> dict[str, Any]:
    """Wait for the job to reach a terminal state."""
    return wait_for_job(
        evalhub_api_base,
        submitted["headers"],
        submitted["job"]["resource"]["id"],
        timeout=JOB_TIMEOUT,
    )


def test_the_api_lists_the_provider_with_the_image_under_test(
    evalhub_api_base: str,
    evalhub_tenant_token: str,
    evalhub_tenant_namespace: str,
    mteb_provider_image: str | None,
) -> None:
    """The instance mounted the provider, and the API serves the image the provider accepted."""
    headers = api_headers(evalhub_tenant_token, evalhub_tenant_namespace)
    listed = {(entry.get("resource") or {}).get("id"): entry for entry in providers(evalhub_api_base, headers)}
    assert PROVIDER_NAME in listed, f"the instance does not list {PROVIDER_NAME}: {sorted(listed)}"
    provider = listed[PROVIDER_NAME]
    benchmarks = [entry.get("id") for entry in provider.get("benchmarks") or []]
    assert BENCHMARK_ID in benchmarks, f"the {PROVIDER_NAME} provider does not serve {BENCHMARK_ID}: {benchmarks}"
    if mteb_provider_image is None:
        pytest.skip("MTEB_IMG is unset; the provider runs the operator's pinned image")
    served = ((provider.get("runtime") or {}).get("k8s") or {}).get("image")
    assert served == mteb_provider_image, (
        f"the API serves {PROVIDER_NAME} from {served}, not the image the provider config names ({mteb_provider_image})"
    )


def test_the_job_is_accepted_with_the_requested_benchmark(submitted: dict[str, Any]) -> None:
    """The API takes the job and echoes back exactly the one benchmark asked for."""
    job = submitted["job"]
    assert job["resource"]["id"], f"the server returned no job id: {job}"
    assert job["status"]["state"] in ("pending", "running"), f"unexpected initial state: {job['status']['state']}"
    submitted_benchmarks = job["benchmarks"]
    assert len(submitted_benchmarks) == 1, (
        f"the job carries {len(submitted_benchmarks)} benchmarks: {submitted_benchmarks}"
    )
    entry = submitted_benchmarks[0]
    assert (entry["id"], entry["provider_id"]) == (BENCHMARK_ID, PROVIDER_NAME)
    assert entry["parameters"]["tasks"] == [TASK], f"the job asks for {entry['parameters'].get('tasks')}, not {TASK}"


def test_the_job_completes(finished: dict[str, Any]) -> None:
    state, message = _summary_status(finished)
    assert state == "completed", f"job {finished['resource']['id']} ended {state}: {message}"
    benchmark_status = (finished["status"]["benchmarks"] or [{}])[0]
    assert benchmark_status["status"] == "completed", (
        f"{BENCHMARK_ID} ended {benchmark_status['status']}: {benchmark_status.get('error_message')}"
    )


def test_the_result_scores_the_task(finished: dict[str, Any]) -> None:
    """The adapter reported the task's score, which is the model and dataset having run.

    MTEB names its metrics `<task>.<split>.<metric>`, so the score is not one of the flat
    names the provider config lists: it is read from the run, not from the config.
    """
    result = benchmark_result(finished, BENCHMARK_ID)
    LOGGER.info("%s result: %s", BENCHMARK_ID, result)
    assert result["provider_id"] == PROVIDER_NAME
    metrics = dict(result.get("metrics") or {})
    assert metrics, f"{BENCHMARK_ID} completed without metrics: {result}"
    for name, value in metrics.items():
        assert isinstance(value, (int, float)), f"metric {name!r} is {value!r}, not a number"
    main_score = f"{TASK}.test.main_score"
    assert main_score in metrics, f"the run reports {sorted(metrics)}, not {main_score}"
    assert 0.0 <= metrics[main_score] <= 1.0, f"{main_score} is {metrics[main_score]!r}, which is not a correlation"
    spearman = f"{TASK}.test.cosine_spearman"
    assert spearman in metrics, f"the run scored {TASK} without its {spearman}: {sorted(metrics)}"


def test_the_result_records_the_embedding_model_it_evaluated(finished: dict[str, Any]) -> None:
    """The job records the model it evaluated, and it is the embedding model, not an endpoint."""
    assert finished["model"]["name"] == embedding_model(), (
        f"the job evaluated {finished['model']['name']}, not {embedding_model()}"
    )
