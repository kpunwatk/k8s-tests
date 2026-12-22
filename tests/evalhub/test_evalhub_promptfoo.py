"""Checks for the Promptfoo adapter: a short promptfoo-eval against the LLM emulator.

Promptfoo runs assertion-based evals (and optional red-team suites) against an
OpenAI-compatible chat endpoint. The section enables the community provider,
submits one bounded `promptfoo-eval` job (the contrib `meta/job.json` smoke:
one prompt, one `contains` assert, `max_concurrency=1`), waits for it to finish,
and asserts numeric `pass_rate` / `n_evaluated` came back. Against the fixtures'
emulator it also checks that the job authenticated at least one model request,
so a silent `completed` without work cannot pass.

Against a thin chat emulator, prefer string asserts:

- `promptfoo-eval` with `contains` / `icontains` (this section) — no LLM judge.
- `promptfoo-rag-quality` with prompts/tests omitted — built-in two-case
  `icontains` fixture, also grader-free.

Do not use `promptfoo-redteam*` (including the documented CI
`promptfoo-redteam-quick`) against the emulator alone: every red-team benchmark
requires `generation_provider` plus a real grader. A dumb reply cannot
reliably generate attacks or grade them.

The section is opt-in and slow: the adapter image is large, and a cold run
spends minutes on Kind. It is never part of a default run:
`k8s-tests test --section adapters-promptfoo` (or `--adapter-promptfoo`)
runs it alone, into its own report.

`PROMPTFOO_IMG` points EvalHub's provider at the image the run built, so the
checks exercise the checkout rather than the operator's pin. The operator
template already ships `evalhub-provider-promptfoo-image`; pass
`--promptfoo-img` / omit it on the registry path so `images-all` stages the
pushed ref. Use `PROMPTFOO_ALLOW_PINNED_IMAGE=1` to test the pin on purpose.

A thin emulator may fail string asserts when its reply does not contain the
expected token; the job still reaches `completed` with `pass_rate` 0 as long as
`/v1/chat/completions` answers. If this section stays red on transport (not
scoring), point `MODEL_URL` / `MODEL_KEY` at a real OpenAI-compatible chat
endpoint.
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
    read_evalhub,
    submit_job,
    system_provider_shipped,
    wait_for_container_env,
    wait_for_job,
)
from utilities.model import ModelEndpoint, external_model_url
from utilities.portforward import allocate_local_ports, port_forward, release_local_ports

LOGGER = logging.getLogger(__name__)

pytestmark = [pytest.mark.evalhub, pytest.mark.adapters, pytest.mark.promptfoo]

PROVIDER_NAME = "promptfoo"
# Contrib-documented smoke (adapters/promptfoo/meta/job.json). String asserts
# stay grader-free against a thin emulator; red-team suites do not.
BENCHMARK_ID = "promptfoo-eval"
# Built-in / red-team IDs the provider must still advertise even though this
# section only runs the string-assert smoke above.
LISTED_BENCHMARKS = (
    "promptfoo-eval",
    "promptfoo-rag-quality",
    "promptfoo-redteam-quick",
)
PROMPT = "Say hello to {{name}}"
TESTS = [{"vars": {"name": "World"}, "assert": [{"type": "contains", "value": "World"}]}]
# Bound Kind/Podman: one case, serial completions.
MAX_CONCURRENCY = 1
PRIMARY_METRIC = "pass_rate"
# Cold run: pull the adapter image and start promptfoo eval.
JOB_TIMEOUT = 3600
# Own port base: session EvalHub 18001, ATIF 18010, MTEB 18020, PyRIT 18030, LMEval 18040.
PROMPTFOO_FORWARDED_PORT = 18050


def job_payload(model: ModelEndpoint, credentials_secret: str | None) -> dict[str, Any]:
    """The job body a user would submit for one bounded Promptfoo string-assert eval."""
    payload: dict[str, Any] = {
        "name": f"model-{PROVIDER_NAME}-eval-smoke",
        "model": {
            "url": model.url,
            "name": model.name,
        },
        "benchmarks": [
            {
                "id": BENCHMARK_ID,
                "provider_id": PROVIDER_NAME,
                "parameters": {
                    "prompts": [PROMPT],
                    "tests": TESTS,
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


DISABLE_JOB_NETWORK_POLICY = "EVALHUB_DISABLE_JOB_NETWORK_POLICY"


@pytest.fixture(scope="module")
def promptfoo_enabled(
    request: pytest.FixtureRequest,
    dynamic_client: Any,
    api_client: client.ApiClient,
    core_client: client.CoreV1Api,
    apps_client: client.AppsV1Api,
    evalhub_instance: dict[str, Any],
    evalhub_instance_namespace: str,
    namespace: str,
) -> list[str]:
    """Disable job NP for this section, add `promptfoo`, wait for the rollout.

    Restores the previous NetworkPolicy env (or removes it) when the module ends,
    so a later EvalHub section does not inherit the Kind-only disable.
    """
    if not system_provider_shipped(core_client, namespace, PROVIDER_NAME):
        pytest.skip(
            f"operator namespace {namespace} has no labelled {PROVIDER_NAME} provider ConfigMap; "
            "needs the eval-hub catalog entry and a trustyai-service-operator sync that ships "
            f"configmaps/evalhub for {PROVIDER_NAME}"
        )

    api_version = evalhub_api_version(api_client)
    # Kind/kindnet blackholes job egress under an Ingress-only NetworkPolicy.
    # Scope the disable to this section only — not every evalhub check.
    current = read_evalhub(dynamic_client, api_version, EVALHUB_NAME, evalhub_instance_namespace)
    env_now = list((current.get("spec") or {}).get("env") or [])
    previous = next(
        (entry.get("value") for entry in env_now if entry.get("name") == DISABLE_JOB_NETWORK_POLICY),
        None,
    )

    def restore_job_network_policy() -> None:
        observed = read_evalhub(dynamic_client, api_version, EVALHUB_NAME, evalhub_instance_namespace)
        env = [
            entry
            for entry in list((observed.get("spec") or {}).get("env") or [])
            if entry.get("name") != DISABLE_JOB_NETWORK_POLICY
        ]
        if previous is not None:
            env.append({"name": DISABLE_JOB_NETWORK_POLICY, "value": previous})
        patch_instance_spec(
            dynamic_client,
            api_version,
            EVALHUB_NAME,
            evalhub_instance_namespace,
            {"env": env},
        )
        wait_for_container_env(
            apps_client,
            EVALHUB_NAME,
            evalhub_instance_namespace,
            EVALHUB_CONTAINER_NAME,
            DISABLE_JOB_NETWORK_POLICY,
            previous or "",
        )

    # Register before mutation so a failed setup still restores the prior value.
    request.addfinalizer(restore_job_network_policy)

    env_with_disable = [entry for entry in env_now if entry.get("name") != DISABLE_JOB_NETWORK_POLICY]
    env_with_disable.append({"name": DISABLE_JOB_NETWORK_POLICY, "value": "true"})
    patch_instance_spec(
        dynamic_client,
        api_version,
        EVALHUB_NAME,
        evalhub_instance_namespace,
        {"env": env_with_disable},
    )
    wait_for_container_env(
        apps_client,
        EVALHUB_NAME,
        evalhub_instance_namespace,
        EVALHUB_CONTAINER_NAME,
        DISABLE_JOB_NETWORK_POLICY,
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
def promptfoo_provider_image(
    core_client: client.CoreV1Api, namespace: str, promptfoo_enabled: list[str]
) -> str | None:
    """Check that the provider will run the image this run built.

    Returns the image the provider runs - this run's build, or the pin
    `PROMPTFOO_ALLOW_PINNED_IMAGE` was set to accept - or None when
    `PROMPTFOO_IMG` is unset and the pin is what is under test.
    """
    image = os.environ.get("PROMPTFOO_IMG", "").strip()
    running, config_map = provider_image(core_client, namespace, PROVIDER_NAME)
    if not image:
        LOGGER.warning(
            "PROMPTFOO_IMG is unset; the section runs the operator's pinned promptfoo image %s",
            running,
        )
        return None
    if running != image and os.environ.get("PROMPTFOO_ALLOW_PINNED_IMAGE", "").strip() != "1":
        pytest.fail(
            f"the promptfoo provider runs {running} ({namespace}/{config_map}), not {image}. "
            "The provider image is baked into the module operator image from "
            "config/manifests-template when that image is built, so it is fixed before the "
            "operator starts and cannot be patched afterwards: pass this image to a command "
            "that builds and deploys (`k8s-tests --promptfoo-img <image> up`, or `up-registry`) "
            "and run the section against the same value, or set PROMPTFOO_ALLOW_PINNED_IMAGE=1 "
            "to test the operator's pin on purpose.",
            pytrace=False,
        )
    LOGGER.info("the promptfoo provider runs %s (%s/%s)", running, namespace, config_map)
    return running


@pytest.fixture(scope="module")
def evalhub_api_base(
    kube_context: str,
    evalhub_instance_namespace: str,
    promptfoo_enabled: list[str],
) -> Iterator[str]:
    """The instance's API, forwarded once the section's own rollout has finished."""
    (local_port,) = allocate_local_ports(PROMPTFOO_FORWARDED_PORT)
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
    promptfoo_provider_image: str | None,
    core_client: client.CoreV1Api,
    emulator_namespace: str,
) -> dict[str, Any]:
    """Submit the section's one job and keep what the emulator had seen before it.

    Model URL uses the emulator Pod IP (not Service DNS) so the sidecar bypasses
    Kind/Podman kube-proxy the same way the adapters-pyrit section does.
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
    promptfoo_provider_image: str | None,
) -> None:
    """The instance mounted the provider, and the API serves the image the provider accepted."""
    headers = api_headers(evalhub_tenant_token, evalhub_tenant_namespace)
    listed = {(entry.get("resource") or {}).get("id"): entry for entry in providers(evalhub_api_base, headers)}
    assert PROVIDER_NAME in listed, f"the instance does not list {PROVIDER_NAME}: {sorted(listed)}"
    provider = listed[PROVIDER_NAME]
    benchmarks = [entry.get("id") for entry in provider.get("benchmarks") or []]
    for benchmark_id in LISTED_BENCHMARKS:
        assert benchmark_id in benchmarks, (
            f"the {PROVIDER_NAME} provider does not serve {benchmark_id}: {benchmarks}"
        )
    if promptfoo_provider_image is None:
        pytest.skip("PROMPTFOO_IMG is unset; the provider runs the operator's pinned image")
    # encoding/json falls back to the Go field name when json tags are missing, so
    # older EvalHub builds expose "Image" while tagged builds expose "image".
    k8s_runtime = (provider.get("runtime") or {}).get("k8s") or {}
    served = k8s_runtime.get("image") or k8s_runtime.get("Image")
    assert served == promptfoo_provider_image, (
        f"the API serves {PROVIDER_NAME} from {served}, "
        f"not the image the provider config names ({promptfoo_provider_image})"
    )


def test_the_job_is_accepted_with_the_requested_benchmark(submitted: dict[str, Any]) -> None:
    """The API takes the job and echoes back exactly the one bounded eval asked for."""
    job = submitted["job"]
    assert job["resource"]["id"], f"the server returned no job id: {job}"
    assert job["status"]["state"] in ("pending", "running"), f"unexpected initial state: {job['status']['state']}"
    submitted_benchmarks = job["benchmarks"]
    assert len(submitted_benchmarks) == 1, (
        f"the job carries {len(submitted_benchmarks)} benchmarks: {submitted_benchmarks}"
    )
    entry = submitted_benchmarks[0]
    assert (entry["id"], entry["provider_id"]) == (BENCHMARK_ID, PROVIDER_NAME)
    assert entry["parameters"]["prompts"] == [PROMPT], (
        f"the job asks for prompts {entry['parameters'].get('prompts')!r}, not {[PROMPT]!r}"
    )
    assert entry["parameters"]["tests"] == TESTS, (
        f"the job asks for tests {entry['parameters'].get('tests')!r}, not {TESTS!r}"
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
    """The adapter reported pass_rate and scored at least one test case."""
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
        f"{BENCHMARK_ID} completed with n_evaluated={metrics.get('n_evaluated')!r}; "
        "expected at least one scored test case"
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
