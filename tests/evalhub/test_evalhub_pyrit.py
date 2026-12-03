"""Checks for the PyRIT adapter: a short pyrit_scan against the LLM emulator.

PyRIT runs headless `pyrit_scan` scenarios against an OpenAI-compatible chat
endpoint. The section enables the community provider, submits one bounded
`pyrit-scan` job (`garak.encoding` with `max_objectives=1`,
`techniques=["base64"]`, and `max_concurrency=1`), waits for it to finish, and asserts numeric
`pass_rate` / `n_evaluated` came back. Against the fixtures' emulator it also
checks that the job authenticated at least one model request, so a silent
`completed` without work cannot pass.

`garak.encoding` is the contrib-documented fast/smoke scenario. Prefer it over
`foundry.red_team_agent` on Kind: the foundry path pulls the harmbench dataset
(and a large default-run estimate catalog) from HuggingFace, which is brittle
under Kind/Podman DNS.

The section is opt-in and slow: the adapter image is large, PyRIT opens egress
for dataset loading, and a cold run spends minutes on Kind. It is never part of
a default run: `k8s-tests test --section adapters-pyrit` (or `--adapter-pyrit`)
runs it alone, into its own report.

`PYRIT_IMG` points EvalHub's provider at the image the run built, so the checks
exercise the checkout rather than the operator's pin. Until the operator maps a
`RELATED_IMAGE_*` / params.env entry for pyrit, the load path stages the image
into the module template the same way MTEB does, so `image_pull_policy` can be
relaxed for a locally loaded tag.

A thin emulator may fail PyRIT's objective scorer when the judge expects
structured JSON; if this section stays red against the default emulator, point
`MODEL_URL` / `MODEL_KEY` at a real OpenAI-compatible chat endpoint, or pick a
scenario whose scorer accepts the emulator's replies.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from typing import Any

import pytest
from kubernetes import client

from utilities.emulator import auth_state, emulator_pod_ip, model_url
from utilities.evalhub import (
    EVALHUB_CONTAINER_NAME,
    EVALHUB_NAME,
    EVALHUB_SERVICE_PORT,
    api_headers,
    benchmark_result,
    enable_providers,
    evalhub_api_version,
    patch_instance_spec,
    provider_image,
    providers,
    submit_job,
    system_provider_shipped,
    wait_for_container_env,
    wait_for_job,
)
from utilities.model import ModelEndpoint, external_model_url
from utilities.portforward import allocate_local_ports, port_forward, release_local_ports

LOGGER = logging.getLogger(__name__)

pytestmark = [pytest.mark.evalhub, pytest.mark.adapters, pytest.mark.pyrit]

PROVIDER_NAME = "pyrit"
BENCHMARK_ID = "pyrit-scan"
# Contrib-documented fast/smoke scenario (examples/README.md). Kind-friendly
# relative to foundry.red_team_agent, which needs harmbench from HuggingFace.
SCENARIO = "garak.encoding"
# Bound the run: one objective, one encoding technique, serial attacks.
# Prefer "base64" over "baseline" as the requested technique (baseline is
# still often included by garak.encoding as a control). Pair with the
# contrib adapter's on-demand dataset loading (no load_default_datasets
# preload). max_concurrency is submitted so Kind/Podman stays bounded once
# eval-hub-contrib#353 (adapter --max-concurrency wiring) is in the image;
# until then the job stores the parameter but the adapter may ignore it.
MAX_OBJECTIVES = 1
TECHNIQUES = ["base64"]
MAX_CONCURRENCY = 1
PRIMARY_METRIC = "pass_rate"
# Cold run: pull the adapter image, start pyrit_scan's backend, fetch datasets.
JOB_TIMEOUT = 3600
# Own port base: session EvalHub forward is 18001, ATIF 18010, MTEB 18020.
PYRIT_FORWARDED_PORT = 18030


def job_payload(model: ModelEndpoint, credentials_secret: str | None) -> dict[str, Any]:
    """The job body a user would submit for one bounded PyRIT scenario."""
    payload: dict[str, Any] = {
        "name": f"model-{PROVIDER_NAME}-{SCENARIO.replace('.', '-')}",
        "model": {
            "url": model.url,
            "name": model.name,
        },
        "benchmarks": [
            {
                "id": BENCHMARK_ID,
                "provider_id": PROVIDER_NAME,
                "parameters": {
                    "scenario": SCENARIO,
                    "max_objectives": MAX_OBJECTIVES,
                    "techniques": TECHNIQUES,
                    "max_concurrency": MAX_CONCURRENCY,
                },
            }
        ],
    }
    if credentials_secret:
        payload["model"]["auth"] = {"secret_ref": credentials_secret}
    return payload


def _summary_status(job: dict[str, Any]) -> tuple[str, str]:
    """The job's terminal state and the message the platform recorded with it."""
    status = job.get("status") or {}
    benchmark = (status.get("benchmarks") or [{}])[0]
    message = (status.get("message") or {}).get("message") or benchmark.get("error_message") or ""
    if isinstance(message, dict):
        message = message.get("message") or ""
    return status.get("state", ""), str(message)


@pytest.fixture(scope="module")
def pyrit_enabled(
    dynamic_client: Any,
    api_client: client.ApiClient,
    core_client: client.CoreV1Api,
    apps_client: client.AppsV1Api,
    evalhub_instance: dict[str, Any],
    evalhub_instance_namespace: str,
    namespace: str,
) -> list[str]:
    """Disable job NP for this section, add `pyrit`, wait for the rollout."""
    if not system_provider_shipped(core_client, namespace, PROVIDER_NAME):
        pytest.skip(
            f"operator namespace {namespace} has no labelled {PROVIDER_NAME} provider ConfigMap; "
            "needs eval-hub#1343 catalog entry and a trustyai-service-operator sync that ships "
            f"configmaps/evalhub for {PROVIDER_NAME} (and ideally a RELATED_IMAGE_* / params.env "
            "mapping before dropping module-template staging)"
        )

    api_version = evalhub_api_version(api_client)
    # Kind/kindnet blackholes job egress under an Ingress-only NetworkPolicy.
    # Scope the disable to this section only — not every evalhub check.
    patch_instance_spec(
        dynamic_client,
        api_version,
        EVALHUB_NAME,
        evalhub_instance_namespace,
        {"env": [{"name": "EVALHUB_DISABLE_JOB_NETWORK_POLICY", "value": "true"}]},
    )
    wait_for_container_env(
        apps_client,
        EVALHUB_NAME,
        evalhub_instance_namespace,
        EVALHUB_CONTAINER_NAME,
        "EVALHUB_DISABLE_JOB_NETWORK_POLICY",
        "true",
    )
    return enable_providers(
        dynamic_client,
        apps_client,
        core_client,
        api_version,
        EVALHUB_NAME,
        evalhub_instance_namespace,
        [PROVIDER_NAME],
    )


@pytest.fixture(scope="module")
def pyrit_provider_image(core_client: client.CoreV1Api, namespace: str, pyrit_enabled: list[str]) -> str | None:
    """Check that the provider will run the image this run built.

    Returns the image the provider runs - this run's build, or the pin
    `PYRIT_ALLOW_PINNED_IMAGE` was set to accept - or None when `PYRIT_IMG` is
    unset and the pin is what is under test.
    """
    image = os.environ.get("PYRIT_IMG", "").strip()
    running, config_map = provider_image(core_client, namespace, PROVIDER_NAME)
    if not image:
        LOGGER.warning("PYRIT_IMG is unset; the section runs the operator's pinned pyrit image %s", running)
        return None
    if running != image and os.environ.get("PYRIT_ALLOW_PINNED_IMAGE", "").strip() != "1":
        pytest.fail(
            f"the pyrit provider runs {running} ({namespace}/{config_map}), not {image}. "
            "The provider image is baked into the module operator image from "
            "config/manifests-template when that image is built, so it is fixed before the "
            "operator starts and cannot be patched afterwards: pass this image to a command "
            "that builds and deploys (`k8s-tests --pyrit-img <image> up`, or `up-registry`) and "
            "run the section against the same value, or set PYRIT_ALLOW_PINNED_IMAGE=1 to test "
            "the operator's pin on purpose.",
            pytrace=False,
        )
    LOGGER.info("the pyrit provider runs %s (%s/%s)", running, namespace, config_map)
    return running


@pytest.fixture(scope="module")
def evalhub_api_base(
    kube_context: str,
    evalhub_instance_namespace: str,
    pyrit_enabled: list[str],
) -> Iterator[str]:
    """The instance's API, forwarded once the section's own rollout has finished."""
    (local_port,) = allocate_local_ports(PYRIT_FORWARDED_PORT)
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
def tenant_ready(evalhub_tenant_ca: None, evalhub_model_credentials: str | None) -> str | None:
    """Provision the tenant for a job: RBAC, job-access bindings, CA, and model Secret."""
    return evalhub_model_credentials


@pytest.fixture(scope="module")
def submitted(
    evalhub_api_base: str,
    evalhub_tenant_token: str,
    evalhub_tenant_namespace: str,
    tenant_ready: str | None,
    model_endpoint: ModelEndpoint,
    pyrit_provider_image: str | None,
    core_client: client.CoreV1Api,
    emulator_namespace: str,
) -> dict[str, Any]:
    """Submit the section's one job and keep what the emulator had seen before it.

    Model URL uses the emulator Pod IP (not Service DNS) so the sidecar bypasses
    Kind/Podman kube-proxy under attack fan-out.
    """
    endpoint = model_endpoint
    if external_model_url() is None:
        endpoint = ModelEndpoint(
            url=model_url(host=emulator_pod_ip(core_client, emulator_namespace)),
            name=model_endpoint.name,
            auth_secret_name=model_endpoint.auth_secret_name,
            credential=model_endpoint.credential,
            observes_requests=model_endpoint.observes_requests,
            state_url=model_endpoint.state_url,
        )
    payload = job_payload(endpoint, tenant_ready)
    headers = api_headers(evalhub_tenant_token, evalhub_tenant_namespace)
    before = auth_state(endpoint.state_url) if endpoint.state_url else None
    job = submit_job(evalhub_api_base, headers, payload)
    return {"job": job, "headers": headers, "payload": payload, "auth_before": before}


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
    pyrit_provider_image: str | None,
) -> None:
    """The instance mounted the provider, and the API serves the image the provider accepted."""
    headers = api_headers(evalhub_tenant_token, evalhub_tenant_namespace)
    listed = {(entry.get("resource") or {}).get("id"): entry for entry in providers(evalhub_api_base, headers)}
    assert PROVIDER_NAME in listed, f"the instance does not list {PROVIDER_NAME}: {sorted(listed)}"
    provider = listed[PROVIDER_NAME]
    benchmarks = [entry.get("id") for entry in provider.get("benchmarks") or []]
    assert BENCHMARK_ID in benchmarks, f"the {PROVIDER_NAME} provider does not serve {BENCHMARK_ID}: {benchmarks}"
    if pyrit_provider_image is None:
        pytest.skip("PYRIT_IMG is unset; the provider runs the operator's pinned image")
    # encoding/json falls back to the Go field name when json tags are missing, so
    # older EvalHub builds expose "Image" while tagged builds expose "image".
    k8s_runtime = (provider.get("runtime") or {}).get("k8s") or {}
    served = k8s_runtime.get("image") or k8s_runtime.get("Image")
    assert served == pyrit_provider_image, (
        f"the API serves {PROVIDER_NAME} from {served}, "
        f"not the image the provider config names ({pyrit_provider_image})"
    )


def test_the_job_is_accepted_with_the_requested_benchmark(submitted: dict[str, Any]) -> None:
    """The API takes the job and echoes back exactly the one bounded scenario asked for."""
    job = submitted["job"]
    assert job["resource"]["id"], f"the server returned no job id: {job}"
    assert job["status"]["state"] in ("pending", "running"), f"unexpected initial state: {job['status']['state']}"
    submitted_benchmarks = job["benchmarks"]
    assert len(submitted_benchmarks) == 1, (
        f"the job carries {len(submitted_benchmarks)} benchmarks: {submitted_benchmarks}"
    )
    entry = submitted_benchmarks[0]
    assert (entry["id"], entry["provider_id"]) == (BENCHMARK_ID, PROVIDER_NAME)
    assert entry["parameters"]["scenario"] == SCENARIO, (
        f"the job asks for scenario {entry['parameters'].get('scenario')!r}, not {SCENARIO!r}"
    )
    assert entry["parameters"]["max_objectives"] == MAX_OBJECTIVES, (
        f"the job asks for max_objectives {entry['parameters'].get('max_objectives')!r}, not {MAX_OBJECTIVES}"
    )
    assert entry["parameters"]["techniques"] == TECHNIQUES, (
        f"the job asks for techniques {entry['parameters'].get('techniques')!r}, not {TECHNIQUES!r}"
    )
    assert entry["parameters"]["max_concurrency"] == MAX_CONCURRENCY, (
        f"the job asks for max_concurrency {entry['parameters'].get('max_concurrency')!r}, not {MAX_CONCURRENCY}"
    )


def test_the_job_completes(finished: dict[str, Any]) -> None:
    state, message = _summary_status(finished)
    assert state == "completed", f"job {finished['resource']['id']} ended {state}: {message}"
    benchmark_status = (finished["status"]["benchmarks"] or [{}])[0]
    assert benchmark_status["status"] == "completed", (
        f"{BENCHMARK_ID} ended {benchmark_status['status']}: {benchmark_status.get('error_message')}"
    )


def test_the_result_scores_pass_rate(finished: dict[str, Any]) -> None:
    """The adapter reported pass_rate and scored at least one objective."""
    result = benchmark_result(finished, BENCHMARK_ID)
    LOGGER.info("%s result: %s", BENCHMARK_ID, result)
    assert result["provider_id"] == PROVIDER_NAME
    metrics = dict(result.get("metrics") or {})
    assert metrics, f"{BENCHMARK_ID} completed without metrics: {result}"
    for name, value in metrics.items():
        assert isinstance(value, (int, float)), f"metric {name!r} is {value!r}, not a number"
    assert PRIMARY_METRIC in metrics, f"the run reports {sorted(metrics)}, not {PRIMARY_METRIC}"
    assert 0.0 <= metrics[PRIMARY_METRIC] <= 1.0, (
        f"{PRIMARY_METRIC} is {metrics[PRIMARY_METRIC]!r}, which is not a rate"
    )
    assert metrics.get("n_evaluated", 0) >= 1, (
        f"{BENCHMARK_ID} completed with n_evaluated={metrics.get('n_evaluated')!r}; expected at least one scored probe"
    )


def test_the_job_reached_the_model(
    finished: dict[str, Any],
    submitted: dict[str, Any],
    model_endpoint: ModelEndpoint,
) -> None:
    """The emulator authenticated the job's model requests, so the job did the work."""
    if not model_endpoint.observes_requests or not model_endpoint.state_url:
        pytest.skip(f"MODEL_URL is set ({model_endpoint.url}); a real endpoint does not report the requests it served")
    state = auth_state(model_endpoint.state_url)
    before = submitted["auth_before"]
    assert state["authenticated_requests"] > before["authenticated_requests"], (
        f"job {finished['resource']['id']} reported {finished['status']['state']} but the emulator authenticated "
        f"no model request; before={before}, after={state}"
    )
    assert state["last_authenticated_path"].startswith("/v1/"), (
        f"the last authenticated request was {state['last_authenticated_path']!r}, not a model endpoint"
    )
