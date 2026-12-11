"""Probe a rope-scaled DFlash2 package past the native 262,144-token context, one serving container or live server.

Two retrieval prompts built from the frozen workload's service-record catalog are sent to
`flare run PACKAGE` (or to an already-running endpoint via `--base-url`) through the native HTTP
service: by default one past the native context (sent first, so no prefix is reused) and one below
it, or a descending `--lengths` sweep with optional `--prepend-image` for multimodal M-RoPE
validation. Each prompt records whether the three quoted records came back, the offered and accepted
draft counts, accepted drafts per speculative round, and output tokens per second; `summary.json`
evaluates acceptance against the 10 % criterion. The driver is an HTTP client; it never starts a
model from Python, and the frozen 28-case workload is untouched.
"""

from __future__ import annotations

import argparse
import base64
import inspect
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import threading
import time
import zlib

from qualify import speculative_benchmark
from qualify.dflash2_served import PORT, Server, container_command, drafts_by_source, healthy
from qualify.provenance import write_json
from qualify.speculative_workload import SAMPLING, _catalog, _message, json_bytes, value_sha

NATIVE_CONTEXT = 262_144
# Measured on the frozen workload: `long-services-768` renders to 51,172 prompt tokens.
TOKENS_PER_RECORD = 51_172 / 768
CRITERION = 0.9
IMAGE_SIZE = 448
IMAGE_COLORS = ("red", "blue")
MIN_IMAGE_TOKENS = 4
IDLE_METRICS = ("flare_active_requests", "flare_pending_requests", "flare_http_inflight_requests")


def records_for(tokens, tokens_per_record=TOKENS_PER_RECORD):
    """The catalog size whose prompt renders to about `tokens` prompt tokens at `tokens_per_record`."""
    return max(3, round(tokens / tokens_per_record))


def record_ids(records):
    return (7, records // 2, records - 1)


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack("!I", len(data)) + kind + data + struct.pack("!I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def png_two_half_data_url(
    width: int = IMAGE_SIZE,
    height: int = IMAGE_SIZE,
    left_rgb: tuple[int, int, int] = (220, 20, 20),
    right_rgb: tuple[int, int, int] = (20, 60, 220),
) -> str:
    """Encode a deterministic two-half RGB PNG as a base64 data URI using standard-library modules only."""
    left_width = width // 2
    right_width = width - left_width
    row = b"\x00" + bytes(left_rgb) * left_width + bytes(right_rgb) * right_width
    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(row * height, level=9))
        + _png_chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def prompt(records, *, model, prepend_image=False):
    """The workload's long-services request over a `records`-record catalog, as a benchmark case."""
    first, middle, last = record_ids(records)
    if prepend_image:
        messages = [
            _message("system", "Use only the supplied image and service records."),
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": png_two_half_data_url()}},
                {"type": "text", "text": _catalog(records)},
            ]},
            _message("user", f"First state the two solid colors visible in the left and right halves of the image. "
                             f"Then compare service-{first:04d}, service-{middle:04d}, and service-{last:04d}. Quote each "
                             "timeout, retry limit, and owner, then recommend which deserves the first retry-policy review."),
        ]
        case_id = f"long-services-img-{records}"
        semantics = {"kind": "text", "image_colors": list(IMAGE_COLORS)}
    else:
        messages = [
            _message("system", "Use only the supplied service records."),
            _message("user", _catalog(records)),
            _message("user", f"Compare service-{first:04d}, service-{middle:04d}, and service-{last:04d}. Quote each "
                             "timeout, retry limit, and owner, then recommend which deserves the first retry-policy review."),
        ]
        case_id = f"long-services-{records}"
        semantics = {"kind": "text"}
    request = dict(model=model, messages=messages,
        tools=[], chat_template_kwargs={"enable_thinking": False, "add_generation_prompt": True},
        **SAMPLING, seed=48200 + records, max_tokens=512, stream=True, stream_options={"include_usage": True},
        # No token-id echo: the first event would carry the whole prompt's ids, and a prompt past the
        # native context renders that line beyond the benchmark reader's 1 MiB line bound.
        return_token_ids=False, return_token_timestamps=False)
    return dict(id=case_id, request=request, request_sha256=value_sha(request),
                prompt_tokens=[], expected_output_semantics=semantics)


def expected_values(records):
    """The `timeout_ms`, `retry_limit`, and `owner` values of the three quoted records, as `_catalog` prints them."""
    return {f"service-{i:04d}": {"timeout_ms": str(700 + i % 13 * 50), "retry_limit": str(i % 4), "owner": f"team-{i % 17:02d}"}
            for i in record_ids(records)}


def check_retrieval(text, expected):
    """Every expected value appears in the answer; records whose values are missing are listed."""
    missing = {record: [field for field, value in fields.items() if value not in text]
               for record, fields in expected.items()}
    return {"passed": not any(missing.values()), "missing": {k: v for k, v in missing.items() if v}}


def check_visual(text, colors, usage, *, require_past_native=True):
    """Verify word-boundary color grounding, non-zero M-RoPE image tokens, and (when past-native) temporal text length."""
    missing_colors = [color for color in colors if not re.search(rf"\b{re.escape(color)}\b", text, re.IGNORECASE)]
    details = usage.get("prompt_tokens_details") or {}
    multimodal = details.get("multimodal_tokens") or {}
    image_tokens = multimodal.get("image") or 0
    prompt_tokens = usage.get("prompt_tokens") or 0
    text_tokens = prompt_tokens - image_tokens
    image_tokens_ok = image_tokens >= MIN_IMAGE_TOKENS
    text_exceeds_native = text_tokens > NATIVE_CONTEXT
    return {
        "passed": bool(not missing_colors and image_tokens_ok and (text_exceeds_native if require_past_native else True)),
        "expected_colors": list(colors),
        "missing_colors": missing_colors,
        "image_tokens": image_tokens,
        "image_tokens_ok": image_tokens_ok,
        "text_tokens": text_tokens,
        "text_exceeds_native": text_exceeds_native,
    }


def is_server_idle(metrics):
    return all(metrics.get(key) == 0 for key in IDLE_METRICS)


def wait_idle(base_url, path, timeout, *, read_metrics=speculative_benchmark.read_metrics, sleep=time.sleep):
    """Poll `/metrics` until no requests are active, pending, or HTTP in-flight."""
    deadline = time.monotonic() + min(30, timeout)
    while True:
        values = read_metrics(base_url, path, min(timeout, 10))
        if is_server_idle(values):
            return values
        if time.monotonic() >= deadline:
            raise TimeoutError("live server did not become idle within bounded wait")
        sleep(0.1)


def is_isolated(delta):
    """True when `/metrics` delta reflects exactly one admitted and completed request with zero failures."""
    return (
        delta.get("flare_requests_admitted_total") == 1
        and delta.get("flare_requests_completed_total") == 1
        and delta.get("flare_requests_failed_total", 0) == 0
    )


def draft_counts(delta):
    rounds = speculative_benchmark.round_metrics(delta)["shapes"]
    offered = sum(row.get("offered_drafts", 0) for row in rounds)
    accepted = sum(row.get("accepted_drafts", 0) for row in rounds)
    launches = sum(row.get("rounds", 0) for row in rounds)
    return {"offered_drafts": offered, "accepted_drafts": accepted, "speculative_rounds": launches,
            "accepted_per_round": accepted / launches if launches else None,
            "acceptance_rate": accepted / offered if offered else None,
            "rounds_by_shape": rounds, "drafts_by_source": drafts_by_source(delta)}


def bucket(observation, expected, delta, *, visual_expected=None, require_visual_past_native=True, target_tokens=None):
    analysis = observation["analysis"]
    usage = analysis.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    elapsed = observation.get("elapsed_ns")
    generated = usage.get("completion_tokens") or 0
    row = {"case": observation["case"], "prompt_tokens": usage.get("prompt_tokens"),
           "cached_tokens": details.get("cached_tokens"),
           "multimodal_tokens": details.get("multimodal_tokens"),
           "generated_tokens": generated, "finish_reason": analysis["finish_reason"],
           "completed": "client_error" not in observation and analysis["checks"]["no_stream_error"]
                        and analysis["checks"]["one_valid_terminal"],
           "client_error": observation.get("client_error"),
           # Over the whole request, prefill included; no per-token timestamps are requested.
           "request_seconds": elapsed / 1e9 if elapsed else None,
           "output_tokens_per_second": generated / (elapsed / 1e9) if elapsed else None,
           "isolated": is_isolated(delta),
           "retrieval": check_retrieval(analysis["content"], expected), "expected_values": expected,
           **draft_counts(delta)}
    if target_tokens is not None:
        row["target_tokens"] = target_tokens
    if visual_expected is not None:
        row["visual_check"] = check_visual(
            analysis["content"], visual_expected, usage, require_past_native=require_visual_past_native
        )
    return row


def summary(past_native, sub_native, *, prepend_image=False, require_isolated=False):
    past_apr = past_native.get("accepted_per_round")
    sub_apr = sub_native.get("accepted_per_round")
    ratio = past_apr / sub_apr if past_apr is not None and sub_apr is not None and sub_apr > 0 else None
    completed_ok = bool(past_native.get("completed") and sub_native.get("completed"))
    retrieval = past_native["retrieval"]["passed"] and sub_native["retrieval"]["passed"]
    past_native_long_enough = (past_native["prompt_tokens"] or 0) > NATIVE_CONTEXT
    visual_ok = (
        past_native["visual_check"]["passed"]
        and past_native["visual_check"]["text_exceeds_native"]
        and sub_native["visual_check"]["passed"]
    ) if prepend_image else True
    isolated_ok = (past_native["isolated"] and sub_native["isolated"]) if require_isolated else True
    return {"past_native": past_native, "sub_native": sub_native, "ratio": ratio, "criterion": CRITERION,
            "retrieval_passed": retrieval, "past_native_exceeds_native_context": past_native_long_enough,
            "criterion_met": bool(completed_ok and retrieval and visual_ok and isolated_ok and past_native_long_enough
                                  and ratio is not None and ratio >= CRITERION)}


def sweep_summary(buckets, *, prepend_image=False, require_isolated=False):
    """Aggregate a descending `--lengths` sweep against the longest sub-native baseline."""
    sub_native_rows = [b for b in buckets if b.get("prompt_tokens") is not None and 0 < b["prompt_tokens"] <= NATIVE_CONTEXT]
    past_native_rows = [b for b in buckets if (b.get("prompt_tokens") or 0) > NATIVE_CONTEXT]
    all_valid_prompts = bool(buckets) and all(b.get("prompt_tokens") is not None and b["prompt_tokens"] > 0 for b in buckets)
    baseline = max(sub_native_rows, key=lambda b: b["prompt_tokens"]) if sub_native_rows else None
    ratios = {}
    if baseline is not None and baseline.get("accepted_per_round") is not None and baseline["accepted_per_round"] > 0:
        for row in past_native_rows:
            if row.get("accepted_per_round") is not None:
                key = str(row.get("target_tokens", row["prompt_tokens"]))
                ratios[key] = row["accepted_per_round"] / baseline["accepted_per_round"]
    past_native_minimum = min(ratios.values()) if ratios else None
    all_completed = bool(buckets) and all(b.get("completed") for b in buckets)
    retrieval_passed = bool(buckets) and all(b["retrieval"]["passed"] for b in buckets)
    visual_passed = (
        bool(buckets)
        and all(b["visual_check"]["passed"] for b in buckets)
        and bool(past_native_rows)
        and all(b["visual_check"]["text_exceeds_native"] for b in past_native_rows)
    ) if prepend_image else True
    all_isolated = bool(buckets) and all(b["isolated"] for b in buckets)
    past_native_exceeds_native = bool(past_native_rows)
    if baseline is not None:
        ratio_ok = (
            bool(past_native_rows)
            and len(ratios) == len(past_native_rows)
            and past_native_minimum is not None
            and past_native_minimum >= CRITERION
        )
    else:
        ratio_ok = bool(past_native_rows) and all((b.get("accepted_per_round") or 0) > 0 for b in past_native_rows)
    return {
        "buckets": buckets,
        "sub_native_baseline": baseline["case"] if baseline else None,
        "past_native_ratios": ratios,
        "past_native_minimum": past_native_minimum,
        "criterion": CRITERION,
        "retrieval_passed": retrieval_passed,
        "visual_passed": visual_passed,
        "all_isolated": all_isolated,
        "past_native_exceeds_native_context": past_native_exceeds_native,
        "criterion_met": bool(
            all_completed
            and all_valid_prompts
            and retrieval_passed
            and visual_passed
            and past_native_exceeds_native
            and ratio_ok
            and (all_isolated if require_isolated else True)
        ),
    }


def measure(base_url, case, folder, *, timeout, model_id, idle_wait=None):
    folder.mkdir(parents=True, exist_ok=True)
    read = idle_wait if idle_wait is not None else speculative_benchmark.read_metrics
    before = read(base_url, folder / "metrics-before.txt", timeout)
    observation = speculative_benchmark.stream_request(base_url, case, json_bytes(case["request"]), folder / "request",
                                                       timeout=timeout, barrier=threading.Barrier(1), model_id=model_id)
    after = read(base_url, folder / "metrics-after.txt", timeout)
    return observation, speculative_benchmark.metric_delta(before, after)


def _call_measure(measure_fn, base_url, case, folder, *, timeout, model_id, idle_wait):
    if idle_wait is not None and "idle_wait" in inspect.signature(measure_fn).parameters:
        return measure_fn(base_url, case, folder, timeout=timeout, model_id=model_id, idle_wait=idle_wait)
    return measure_fn(base_url, case, folder, timeout=timeout, model_id=model_id)


def _execute(args, base_url, *, measure_fn, idle_wait):
    lengths = getattr(args, "lengths", None)
    prepend_image = bool(getattr(args, "prepend_image", False))
    require_isolated = bool(getattr(args, "base_url", None))
    visual_expected = IMAGE_COLORS if prepend_image else None
    if lengths:
        ordered = sorted(dict.fromkeys(lengths), reverse=True)
        rows = []
        for length in ordered:
            records = records_for(length)
            case = prompt(records, model=args.model_id, prepend_image=prepend_image)
            name = f"len-{length}" + ("-img" if prepend_image else "")
            observation, delta = _call_measure(measure_fn, base_url, case, args.output / name,
                                               timeout=args.timeout, model_id=args.model_id, idle_wait=idle_wait)
            row = bucket(observation, expected_values(records), delta,
                         visual_expected=visual_expected,
                         require_visual_past_native=length > NATIVE_CONTEXT,
                         target_tokens=length)
            rows.append(row)
            print(json.dumps({name: {k: row[k] for k in ("prompt_tokens", "cached_tokens", "generated_tokens",
                                                         "completed", "isolated", "accepted_per_round",
                                                         "acceptance_rate")}
                              | {"retrieval_passed": row["retrieval"]["passed"]}}), flush=True)
        return sweep_summary(rows, prepend_image=prepend_image, require_isolated=require_isolated)

    buckets = {}
    for name, tokens in (("past_native", args.past_native_tokens), ("sub_native", args.sub_native_tokens)):
        records = records_for(tokens)
        case = prompt(records, model=args.model_id, prepend_image=prepend_image)
        observation, delta = _call_measure(measure_fn, base_url, case, args.output / name,
                                           timeout=args.timeout, model_id=args.model_id, idle_wait=idle_wait)
        buckets[name] = bucket(observation, expected_values(records), delta,
                               visual_expected=visual_expected,
                               require_visual_past_native=name == "past_native")
        print(json.dumps({name: {k: buckets[name][k] for k in ("prompt_tokens", "generated_tokens", "completed",
                                                                "accepted_per_round", "acceptance_rate")}
                          | {"retrieval_passed": buckets[name]["retrieval"]["passed"]}}), flush=True)
    return summary(buckets["past_native"], buckets["sub_native"],
                   prepend_image=prepend_image, require_isolated=require_isolated)


def run(args, *, popen=subprocess.Popen, stop=subprocess.run, ready=healthy, measure=measure, idle_wait=wait_idle):
    args.output.mkdir(parents=True, exist_ok=True)
    live_url = getattr(args, "base_url", None)
    if live_url:
        if not ready(live_url):
            raise RuntimeError(f"{live_url} is not healthy")
        result = _execute(args, live_url, measure_fn=measure, idle_wait=idle_wait)
    else:
        base_url = f"http://127.0.0.1:{args.port}"
        command = container_command(args.image, args.package, name="dflash2-long-context", uid=os.getuid(), gid=os.getgid(),
                                    home=Path.home(), publisher_keys=args.publisher_keys, trust_store=args.trust_store,
                                    port=args.port, max_context_tokens=args.max_context_tokens)
        with Server(command, "dflash2-long-context", base_url, args.output / "server.log",
                    popen=popen, stop=stop, ready=ready, ready_timeout=args.ready_timeout):
            result = _execute(args, base_url, measure_fn=measure, idle_wait=None)
    write_json(args.output / "summary.json", result)
    headline = result.get("ratio", result.get("past_native_minimum"))
    print(json.dumps({"ratio": headline, "criterion": CRITERION, "criterion_met": result["criterion_met"],
                      "output": str(args.output / "summary.json")}), flush=True)
    return result


def _lengths(text: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item) for item in text.split(",") if item)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("lengths must be positive comma-separated integers") from exc
    if not values or any(v <= 0 for v in values):
        raise argparse.ArgumentTypeError("lengths must be positive comma-separated integers")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("lengths must not contain duplicate values")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=None,
                        help="an already-served instance (such as http://127.0.0.1:8100); no container is started")
    parser.add_argument("--image", help="serving image tag, such as local/flare-ignition:a2971de5 (without --base-url)")
    parser.add_argument("--package", type=Path, help="rope-scaled DFlash2 package model.safetensors (without --base-url)")
    parser.add_argument("--publisher-keys", type=Path, help="publisher profile JSON that signed the package (without --base-url)")
    parser.add_argument("--trust-store", type=Path, help="trust store approving that signer (without --base-url)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-id", default="ckpt", help="model id the package's responses carry (a directory export reports its directory name)")
    parser.add_argument("--max-context-tokens", type=int, default=1_048_576, help="served context to request from the package")
    parser.add_argument("--past-native-tokens", type=int, default=320_000, help="target prompt size past the native context")
    parser.add_argument("--sub-native-tokens", type=int, default=200_000, help="target prompt size below the native context")
    parser.add_argument("--lengths", type=_lengths, default=None,
                        help="comma-separated target prompt lengths for a descending sweep (overrides two-bucket defaults)")
    parser.add_argument("--prepend-image", action="store_true",
                        help="prepend a deterministic 448x448 two-half PNG to exercise multimodal M-RoPE offsets")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--timeout", type=float, default=600, help="per-request deadline in seconds")
    parser.add_argument("--ready-timeout", type=float, default=900, help="seconds to wait for /health")
    args = parser.parse_args()
    if not args.base_url and not (args.image and args.package and args.publisher_keys and args.trust_store):
        parser.error("--base-url, or --image, --package, --publisher-keys and --trust-store")
    result = run(args)
    raise SystemExit(0 if result["criterion_met"] else 1)


if __name__ == "__main__":
    main()
