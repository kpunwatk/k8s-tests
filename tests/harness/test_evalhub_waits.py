"""The EvalHub waits, against stub clients: what they pass on, and why it matters.

`wait_for_deployment_available` can only see the Pods a rollout is replacing when it is
given the core client, so a wait that forwards nothing can return while a Pod is still
terminating - and the next check talks to the Service that still routes to it. These
tests pin the forwarding, not the cluster behaviour, so they need no cluster.
"""

from __future__ import annotations

from unittest.mock import Mock

from kubernetes import client

from utilities import evalhub


def _settled_deployment(apps: Mock) -> Mock:
    """A Deployment whose controller has observed the template the operator wrote."""
    deployment = Mock()
    deployment.metadata.generation = 3
    deployment.status.observed_generation = 3
    apps.read_namespaced_deployment.return_value = deployment
    return deployment


def test_the_rollout_wait_hands_the_helper_the_core_client(monkeypatch):
    """A settled Deployment is not enough on its own: the helper has to look for old Pods."""
    apps, core = Mock(spec=client.AppsV1Api), Mock(spec=client.CoreV1Api)
    deployment = _settled_deployment(apps)
    wait = Mock(return_value=deployment)
    monkeypatch.setattr(evalhub, "wait_for_deployment_available", wait)

    assert evalhub.wait_for_rollout(apps, "evalhub", "system", core_client=core) is deployment

    assert wait.call_args.kwargs["core_client"] is core


def test_enabling_a_provider_waits_for_the_rollout_with_the_core_client(monkeypatch):
    """The provider is added to the list it found, and the rollout that mounts it is waited out."""
    apps, core, dynamic = Mock(spec=client.AppsV1Api), Mock(spec=client.CoreV1Api), Mock()
    resource = Mock()
    resource.get.return_value.to_dict.return_value = {"spec": {"providers": ["garak"]}}
    dynamic.resources.get.return_value = resource
    patched, rollout = Mock(), Mock()
    monkeypatch.setattr(evalhub, "patch_instance_spec", patched)
    monkeypatch.setattr(evalhub, "wait_for_provider_config_map", Mock())
    monkeypatch.setattr(evalhub, "wait_for_provider_pods", Mock())
    monkeypatch.setattr(evalhub, "wait_for_rollout", rollout)

    providers = evalhub.enable_providers(dynamic, apps, core, "v1", evalhub.EVALHUB_NAME, "system", ["mteb"])

    # The list is read from the cluster, not from a snapshot, so the provider that was
    # already there is kept rather than replaced by the one this section adds.
    assert providers == ["garak", "mteb"]
    assert patched.call_args.args[-1] == {"providers": ["garak", "mteb"]}
    assert rollout.call_args.kwargs["core_client"] is core
