"""RunPod RTX 4090 VR Pod helper CLI (read-only by default).

Queries live RunPod GPU availability/pricing (On-Demand vs. Spot), lists
existing Network Volumes and Pods, and optionally deploys a UE5.5 Pixel
Streaming pod when explicitly invoked with ``--confirm-spend``.

Requires ``RUNPOD_API_KEY`` in the environment (never hardcoded or printed).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import httpx

RUNPOD_GRAPHQL_URL = "https://api.runpod.io/graphql"
DEFAULT_GPU_FILTER = "RTX 4090"
DEFAULT_IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
RECOMMENDED_REGIONS = ("CA-MTL-1", "US-EAST-1", "US-GA-1", "US-GA-2", "US-IL-1", "US-OH-1")

_GPU_QUERY = """
query GpuTypes {
  gpuTypes {
    id
    displayName
    memoryInGb
    secureCloud
    communityCloud
    securePrice
    communityPrice
    secureSpotPrice
    communitySpotPrice
    lowestPrice(input: { gpuCount: 1 }) {
      minimumBidPrice
      uninterruptablePrice
      stockStatus
    }
  }
}
"""

_MYSELF_QUERY = """
query Myself {
  myself {
    id
    clientBalance
    currentSpendPerHr
    networkVolumes {
      id
      name
      size
      dataCenterId
    }
    pods {
      id
      name
      desiredStatus
      costPerHr
      gpuCount
      machine {
        gpuDisplayName
        dataCenterId
      }
    }
  }
}
"""

_CREATE_POD_MUTATION = """
mutation PodFindAndDeployOnDemand($input: PodFindAndDeployOnDemandInput!) {
  podFindAndDeployOnDemand(input: $input) {
    id
    name
    desiredStatus
    costPerHr
    imageName
    machineId
  }
}
"""

_STOP_POD_MUTATION = """
mutation PodStop($input: PodStopInput!) {
  podStop(input: $input) {
    id
    desiredStatus
  }
}
"""


def _graphql_request(
    api_key: str,
    query: str,
    variables: dict[str, Any] | None = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload: dict[str, Any] = {"query": query}
    if variables:
        payload["variables"] = variables

    with httpx.Client(timeout=timeout) as client:
        resp = client.post(RUNPOD_GRAPHQL_URL, headers=headers, json=payload)
        resp.raise_for_status()
        body = resp.json()

    if body.get("errors"):
        messages = "; ".join(str(err.get("message", err)) for err in body["errors"])
        raise RuntimeError(f"RunPod GraphQL error: {messages}")
    return body.get("data", {})


def format_gpu_pricing(gpu_types: list[dict[str, Any]], gpu_filter: str = DEFAULT_GPU_FILTER) -> list[dict[str, Any]]:
    needle = (gpu_filter or "").strip().lower()
    rows: list[dict[str, Any]] = []
    for gpu in gpu_types:
        name = str(gpu.get("displayName") or gpu.get("id") or "")
        if needle and needle not in name.lower() and needle not in str(gpu.get("id") or "").lower():
            continue
        lowest = gpu.get("lowestPrice") or {}
        rows.append(
            {
                "id": gpu.get("id"),
                "display_name": name,
                "vram_gb": gpu.get("memoryInGb"),
                "secure_on_demand_hr": gpu.get("securePrice"),
                "community_on_demand_hr": gpu.get("communityPrice"),
                "secure_spot_hr": gpu.get("secureSpotPrice"),
                "community_spot_hr": gpu.get("communitySpotPrice"),
                "lowest_on_demand_hr": lowest.get("uninterruptablePrice"),
                "lowest_spot_hr": lowest.get("minimumBidPrice"),
                "stock_status": lowest.get("stockStatus"),
            }
        )
    return rows


def build_deploy_input(
    *,
    name: str,
    gpu_type_id: str,
    cloud_type: str,
    volume_gb: int,
    container_disk_gb: int,
    network_volume_id: str | None,
    image_name: str,
) -> dict[str, Any]:
    pod_input: dict[str, Any] = {
        "name": name,
        "imageName": image_name,
        "gpuTypeId": gpu_type_id,
        "gpuCount": 1,
        "cloudType": cloud_type,
        "containerDiskInGb": container_disk_gb,
        "volumeInGb": 0 if network_volume_id else volume_gb,
        "volumeMountPath": "/workspace",
        "ports": "8000/http,8088/http,8888/http,22/tcp",
        "env": [
            {"key": "SCHEDULER_ENABLED", "value": "false"},
            {"key": "UNREAL_MCP_MOCK", "value": "false"},
            {"key": "VISI_REPO_URL", "value": "https://github.com/MiahMontgomery/VISI.git"},
        ],
    }
    if network_volume_id:
        pod_input["networkVolumeId"] = network_volume_id
    return pod_input


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VISI World RunPod RTX 4090 helper CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    check_p = sub.add_parser("check", help="Check live balance, volumes, pods, and RTX 4090 pricing (read-only)")
    check_p.add_argument("--gpu", default=DEFAULT_GPU_FILTER, help="GPU substring filter (default: 'RTX 4090')")

    deploy_p = sub.add_parser("deploy", help="Deploy a RunPod GPU pod (requires --confirm-spend)")
    deploy_p.add_argument("--name", default="visi-ue5-world", help="Pod display name")
    deploy_p.add_argument("--gpu-id", default="NVIDIA GeForce RTX 4090", help="Exact RunPod gpuTypeId")
    deploy_p.add_argument("--cloud", choices=["SECURE", "COMMUNITY"], default="COMMUNITY")
    deploy_p.add_argument("--volume-gb", type=int, default=100, help="Local volume size if no Network Volume ID")
    deploy_p.add_argument("--container-disk-gb", type=int, default=40)
    deploy_p.add_argument("--network-volume-id", default="", help="Existing RunPod Network Volume ID")
    deploy_p.add_argument("--image", default=DEFAULT_IMAGE)
    deploy_p.add_argument(
        "--confirm-spend",
        action="store_true",
        help="Required safety flag to actually start billing a GPU pod",
    )

    stop_p = sub.add_parser("stop", help="Stop a running pod to halt GPU billing")
    stop_p.add_argument("pod_id", help="RunPod Pod ID to stop")

    args = parser.parse_args(argv)
    api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not api_key:
        print("ERROR: RUNPOD_API_KEY environment variable is not set.", file=sys.stderr)
        return 2

    if args.command == "check":
        myself = _graphql_request(api_key, _MYSELF_QUERY).get("myself", {})
        gpus = _graphql_request(api_key, _GPU_QUERY).get("gpuTypes", [])
        summary = {
            "balance_usd": myself.get("clientBalance"),
            "current_spend_per_hr": myself.get("currentSpendPerHr"),
            "network_volumes": myself.get("networkVolumes") or [],
            "pods": myself.get("pods") or [],
            "matching_gpus": format_gpu_pricing(gpus, args.gpu),
            "recommended_regions": list(RECOMMENDED_REGIONS),
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "deploy":
        pod_input = build_deploy_input(
            name=args.name,
            gpu_type_id=args.gpu_id,
            cloud_type=args.cloud,
            volume_gb=args.volume_gb,
            container_disk_gb=args.container_disk_gb,
            network_volume_id=args.network_volume_id.strip() or None,
            image_name=args.image,
        )
        if not args.confirm_spend:
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "message": "Pass --confirm-spend to launch this pod and begin billing.",
                        "pod_input": pod_input,
                    },
                    indent=2,
                )
            )
            return 0
        result = _graphql_request(api_key, _CREATE_POD_MUTATION, {"input": pod_input})
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "stop":
        result = _graphql_request(api_key, _STOP_POD_MUTATION, {"input": {"podId": args.pod_id}})
        print(json.dumps(result, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
