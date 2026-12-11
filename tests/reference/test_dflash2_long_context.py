"""Prompt sizing, retrieval check, draft buckets, and criterion of the long-context probe; no container runs."""

import os
from pathlib import Path
from types import SimpleNamespace

from qualify import dflash2_long_context as lc
from qualify import dflash2_served as ds
from qualify.speculative_workload import _catalog


def test_records_for_sizes_the_catalog_from_the_frozen_long_case():
    assert lc.records_for(51_172) == 768
    assert lc.records_for(320_000) > lc.records_for(200_000) > 768
    assert lc.records_for(320_000) * lc.TOKENS_PER_RECORD > lc.NATIVE_CONTEXT
    assert lc.records_for(0) == 3


def test_prompt_names_three_records_over_one_catalog():
    case = lc.prompt(4800, model="ckpt")
    messages = case["request"]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "user"]
    assert messages[1]["content"] == _catalog(4800) and messages[1]["content"].count("service-4799:") == 1
    assert "service-0007, service-2400, and service-4799" in messages[2]["content"]
    assert case["request"]["max_tokens"] == 512 and case["request"]["model"] == "ckpt"
    assert case["request"]["return_token_ids"] is False and case["request"]["return_token_timestamps"] is False
    assert case["prompt_tokens"] == [] and case["id"] == "long-services-4800"
    assert case["request_sha256"] == lc.value_sha(case["request"])


def test_expected_values_follow_the_catalog_and_retrieval_checks_substrings():
    records = 4800
    expected = lc.expected_values(records)
    catalog = _catalog(records)
    for record, fields in expected.items():
        line = next(line for line in catalog.splitlines() if line.startswith(record + ":"))
        for field, value in fields.items():
            assert f"{field}={value}" in line
    answer = " ".join(f"{record}: " + ", ".join(f"{k} {v}" for k, v in fields.items()) for record, fields in expected.items())
    assert lc.check_retrieval(answer, expected) == {"passed": True, "missing": {}}
    partial = answer.replace(expected["service-4799"]["owner"], "team-??")
    result = lc.check_retrieval(partial, expected)
    assert result["passed"] is False and result["missing"] == {"service-4799": ["owner"]}


def delta(rounds, offered, accepted, width=4):
    return {f'flare_speculative_rounds_total{{batch="1",width="{width}"}}': rounds,
            f'flare_speculative_offered_drafts_total{{batch="1",width="{width}"}}': offered,
            f'flare_speculative_accepted_drafts_total{{batch="1",width="{width}"}}': accepted,
            'flare_speculative_drafts_total{depth="0",source="mtp",outcome="accepted"}': accepted,
            'flare_speculative_rounds_total{batch="1",width="1"}': 10}


def observation(content, prompt_tokens, generated=100, elapsed_ns=2_000_000_000):
    return {"case": "x", "elapsed_ns": elapsed_ns,
            "analysis": {"usage": {"prompt_tokens": prompt_tokens, "completion_tokens": generated},
                         "finish_reason": "stop", "content": content,
                         "checks": {"no_stream_error": True, "one_valid_terminal": True}}}


def test_buckets_and_summary_apply_the_criterion():
    expected = lc.expected_values(4800)
    good = " ".join(v for fields in expected.values() for v in fields.values())
    past = lc.bucket(observation(good, 320_500), expected, delta(100, 300, 180))
    sub = lc.bucket(observation(good, 200_100), expected, delta(100, 300, 190))
    assert past["accepted_per_round"] == 180 / 110 and past["acceptance_rate"] == 0.6
    assert past["drafts_by_source"] == {"mtp": {"accepted": 180}} and past["output_tokens_per_second"] == 50.
    assert past["completed"] and past["retrieval"]["passed"]
    result = lc.summary(past, sub)
    assert result["ratio"] == (180 / 110) / (190 / 110) and result["criterion_met"] is True
    assert result["past_native_exceeds_native_context"] is True

    weak = lc.bucket(observation(good, 320_500), expected, delta(100, 300, 150))
    assert lc.summary(weak, sub)["criterion_met"] is False
    short = lc.bucket(observation(good, 250_000), expected, delta(100, 300, 190))
    assert lc.summary(short, sub)["criterion_met"] is False
    blind = lc.bucket(observation("nothing", 320_500), expected, delta(100, 300, 190))
    assert lc.summary(blind, sub)["retrieval_passed"] is False and lc.summary(blind, sub)["criterion_met"] is False


def test_run_serves_once_and_sends_past_native_first(tmp_path):
    started, sent = [], []

    class Process:
        def __init__(self, command, *, stdout, stderr):
            started.append(command)
            self.returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

    def measure(base_url, case, folder, *, timeout, model_id):
        sent.append(case["id"])
        records = int(case["id"].rsplit("-", 1)[1])
        expected = lc.expected_values(records)
        content = " ".join(v for fields in expected.values() for v in fields.values())
        return observation(content, round(records * lc.TOKENS_PER_RECORD)), delta(100, 300, 180)

    stopped = []
    args = SimpleNamespace(image="img", package=tmp_path / "pk/models/d/e/model.safetensors",
                           publisher_keys=tmp_path / "keys.json", trust_store=tmp_path / "trust.toml",
                           output=tmp_path / "out", model_id="ckpt", max_context_tokens=1_048_576,
                           past_native_tokens=320_000, sub_native_tokens=200_000, port=8111, timeout=1, ready_timeout=1)
    result = lc.run(args, popen=Process, stop=lambda command, **_: stopped.append(command), ready=lambda url: True, measure=measure)
    assert sent == ["long-services-4803", "long-services-3002"]
    command = started[0]
    assert command[command.index("--max-context-tokens") + 1] == "1048576"
    assert command == ds.container_command("img", args.package, name="dflash2-long-context", uid=os.getuid(), gid=os.getgid(),
                                           home=Path.home(), publisher_keys=args.publisher_keys, trust_store=args.trust_store,
                                           port=8111, max_context_tokens=1_048_576)
    assert stopped == [["docker", "stop", "-t", "120", "dflash2-long-context"]]
    assert result["criterion_met"] is True and (tmp_path / "out/summary.json").is_file()


def test_draft_counts_reads_width_16_rounds():
    counts = lc.draft_counts({'flare_speculative_rounds_total{batch="1",width="16"}': 27,
                              'flare_speculative_offered_drafts_total{batch="1",width="16"}': 130,
                              'flare_speculative_accepted_drafts_total{batch="1",width="16"}': 67})
    assert counts["accepted_per_round"] == 67 / 27 and counts["acceptance_rate"] == 67 / 130
    assert [row["width"] for row in counts["rounds_by_shape"]] == [16]


def isolated_delta(rounds, offered, accepted, width=8, *, admitted=1, completed=1, failed=0):
    return delta(rounds, offered, accepted, width=width) | {
        "flare_requests_admitted_total": admitted,
        "flare_requests_completed_total": completed,
        "flare_requests_failed_total": failed,
    }


def rich_observation(content, prompt_tokens, *, cached_tokens=0, image_tokens=None, generated=120, case_id="x"):
    details = {"cached_tokens": cached_tokens}
    if image_tokens is not None:
        details["multimodal_tokens"] = {"image": image_tokens}
    obs = observation(content, prompt_tokens, generated=generated)
    obs["case"] = case_id
    obs["analysis"]["usage"]["prompt_tokens_details"] = details
    return obs


def test_png_two_half_data_url_is_valid_448x448_rgb_png():
    import base64
    import struct

    uri = lc.png_two_half_data_url()
    assert uri.startswith("data:image/png;base64,")
    raw = base64.b64decode(uri.split(",", 1)[1])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert raw[12:16] == b"IHDR"
    width, height, depth, color_type = struct.unpack("!IIBB", raw[16:26])
    assert (width, height, depth, color_type) == (448, 448, 8, 2)


def test_prepend_image_prompt_and_visual_check():
    case = lc.prompt(4800, model="Qwen3.6", prepend_image=True)
    assert case["id"] == "long-services-img-4800"
    content = case["request"]["messages"][1]["content"]
    assert isinstance(content, list) and content[0]["type"] == "image_url"
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert content[1] == {"type": "text", "text": _catalog(4800)}
    assert "left and right halves" in case["request"]["messages"][2]["content"]

    usage_ok = {"prompt_tokens": 319_848, "prompt_tokens_details": {"multimodal_tokens": {"image": 196}}}
    passed = lc.check_visual("The left half is Red and the right half is BLUE.", ("red", "blue"), usage_ok)
    assert passed["passed"] is True and passed["image_tokens"] == 196 and passed["text_tokens"] == 319_652

    # Substring inside another word must not satisfy word-boundary matching.
    partial_word = lc.check_visual("Credibility and blued steel only.", ("red", "blue"), usage_ok)
    assert partial_word["passed"] is False and partial_word["missing_colors"] == ["red", "blue"]

    # Fewer than 4 image tokens fails (guards against zero rope_delta).
    tiny_img = {"prompt_tokens": 319_654, "prompt_tokens_details": {"multimodal_tokens": {"image": 2}}}
    assert lc.check_visual("red and blue", ("red", "blue"), tiny_img)["passed"] is False

    # Text tokens at or below native 262,144 fails.
    short_text = {"prompt_tokens": 262_300, "prompt_tokens_details": {"multimodal_tokens": {"image": 196}}}
    assert lc.check_visual("red and blue", ("red", "blue"), short_text)["passed"] is False


def test_wait_idle_polls_until_zero_and_times_out(tmp_path):
    import pytest

    snapshots = iter([
        {"flare_active_requests": 1, "flare_pending_requests": 0, "flare_http_inflight_requests": 1},
        {"flare_active_requests": 0, "flare_pending_requests": 0, "flare_http_inflight_requests": 0},
    ])
    sleeps = []
    got = lc.wait_idle("http://127.0.0.1:8100", tmp_path / "m.txt", 10,
                       read_metrics=lambda *_: next(snapshots), sleep=sleeps.append)
    assert got["flare_active_requests"] == 0 and len(sleeps) == 1

    with pytest.raises(TimeoutError):
        lc.wait_idle("http://127.0.0.1:8100", tmp_path / "m2.txt", 0,
                     read_metrics=lambda *_: {"flare_active_requests": 1, "flare_pending_requests": 0,
                                              "flare_http_inflight_requests": 1},
                     sleep=lambda _: None)


def test_live_base_url_refuses_unhealthy_server_without_docker(tmp_path):
    import pytest

    started = []
    args = SimpleNamespace(base_url="http://127.0.0.1:8100", output=tmp_path / "out", model_id="Qwen3.6",
                           lengths=(320_000, 200_000), prepend_image=False, timeout=5)
    with pytest.raises(RuntimeError, match="not healthy"):
        lc.run(args, popen=lambda *a, **kw: started.append(a), ready=lambda url: False)
    assert started == []


def test_live_multi_length_sweep_runs_descending_and_checks_isolation(tmp_path):
    sent, started = [], []

    def fake_measure(base_url, case, folder, *, timeout, model_id):
        assert base_url == "http://127.0.0.1:8100" and model_id == "Qwen3.6"
        sent.append(case["id"])
        records = int(case["id"].rsplit("-", 1)[1])
        expected = lc.expected_values(records)
        content = " ".join(v for fields in expected.values() for v in fields.values())
        tokens = round(records * lc.TOKENS_PER_RECORD)
        cached = 0 if len(sent) == 1 else max(0, tokens - 200)
        return rich_observation(content, tokens, cached_tokens=cached, case_id=case["id"]), isolated_delta(40, 280, 180)

    args = SimpleNamespace(base_url="http://127.0.0.1:8100", output=tmp_path / "out", model_id="Qwen3.6",
                           lengths=(10_000, 320_000, 200_000, 500_000), prepend_image=False, timeout=5)
    result = lc.run(args, popen=lambda *a, **kw: started.append(a), ready=lambda url: True, measure=fake_measure)
    assert started == []
    assert sent == [f"long-services-{lc.records_for(n)}" for n in (500_000, 320_000, 200_000, 10_000)]
    assert result["criterion_met"] is True and result["all_isolated"] is True
    assert result["sub_native_baseline"] == f"long-services-{lc.records_for(200_000)}"
    assert result["past_native_minimum"] == 1.0
    assert result["buckets"][0]["cached_tokens"] == 0 and result["buckets"][1]["cached_tokens"] > 0

    # Concurrent request contamination flips isolated and criterion_met to False.
    contaminated = lc.bucket(
        rich_observation(" ".join(v for fields in lc.expected_values(4803).values() for v in fields.values()), 320_000),
        lc.expected_values(4803), isolated_delta(40, 280, 180, admitted=2, completed=2), target_tokens=320_000)
    assert contaminated["isolated"] is False
    assert lc.sweep_summary([contaminated], require_isolated=True)["criterion_met"] is False


def test_live_multimodal_sweep_passes_and_validates_image_tokens(tmp_path):
    def fake_measure(base_url, case, folder, *, timeout, model_id):
        records = int(case["id"].rsplit("-", 1)[1])
        expected = lc.expected_values(records)
        content = "Left is red, right is blue. " + " ".join(v for fields in expected.values() for v in fields.values())
        return rich_observation(content, 319_848, image_tokens=196), isolated_delta(40, 280, 160)

    args = SimpleNamespace(base_url="http://127.0.0.1:8100", output=tmp_path / "out", model_id="Qwen3.6",
                           lengths=(320_000,), prepend_image=True, timeout=5)
    result = lc.run(args, ready=lambda url: True, measure=fake_measure)
    assert result["criterion_met"] is True and result["visual_passed"] is True
    assert result["buckets"][0]["visual_check"]["image_tokens"] == 196
    assert result["buckets"][0]["visual_check"]["text_exceeds_native"] is True


def test_lengths_parser_and_two_bucket_live_isolation(tmp_path):
    import argparse
    import pytest

    assert lc._lengths("10000,320000,500000") == (10000, 320000, 500000)
    for bad in ("", "0", "-5", "abc", "320000,320000"):
        with pytest.raises(argparse.ArgumentTypeError):
            lc._lengths(bad)

    def contaminated_measure(base_url, case, folder, *, timeout, model_id):
        records = int(case["id"].rsplit("-", 1)[1])
        expected = lc.expected_values(records)
        content = " ".join(v for fields in expected.values() for v in fields.values())
        return rich_observation(content, round(records * lc.TOKENS_PER_RECORD)), isolated_delta(40, 280, 180, admitted=2)

    args = SimpleNamespace(base_url="http://127.0.0.1:8100", output=tmp_path / "out", model_id="Qwen3.6",
                           past_native_tokens=320_000, sub_native_tokens=200_000, lengths=None,
                           prepend_image=False, timeout=5)
    result = lc.run(args, ready=lambda url: True, measure=contaminated_measure)
    assert result["criterion_met"] is False


def test_sweep_summary_fails_on_zero_or_none_past_native_acceptance_and_missing_prompt_tokens():
    expected = lc.expected_values(4803)
    good = " ".join(v for fields in expected.values() for v in fields.values())
    sub = lc.bucket(rich_observation(good, 200_000, case_id="sub"), expected, isolated_delta(40, 280, 180), target_tokens=200_000)
    past_ok = lc.bucket(rich_observation(good, 320_000, case_id="p320"), expected, isolated_delta(40, 280, 180), target_tokens=320_000)
    past_zero = lc.bucket(rich_observation(good, 500_000, case_id="p500"), expected, isolated_delta(40, 280, 0), target_tokens=500_000)
    no_rounds = {"flare_requests_admitted_total": 1, "flare_requests_completed_total": 1, "flare_requests_failed_total": 0}
    past_none = lc.bucket(rich_observation(good, 500_000, case_id="p500n"), expected, no_rounds, target_tokens=500_000)
    assert past_zero["accepted_per_round"] == 0.0 and past_none["accepted_per_round"] is None

    res_zero = lc.sweep_summary([past_zero, past_ok, sub], require_isolated=True)
    assert res_zero["past_native_ratios"]["500000"] == 0.0 and res_zero["criterion_met"] is False
    res_none = lc.sweep_summary([past_none, past_ok, sub], require_isolated=True)
    assert res_none["criterion_met"] is False

    # Failed bucket with prompt_tokens=None must not become sub_native_baseline or pass.
    missing_tokens = lc.bucket(rich_observation(good, None, case_id="failed"), expected, isolated_delta(40, 280, 180), target_tokens=500_000)
    res_missing = lc.sweep_summary([missing_tokens, past_ok], require_isolated=True)
    assert res_missing["sub_native_baseline"] is None and res_missing["criterion_met"] is False

    # Two-bucket summary reports 0.0 (not None) when past accepted_per_round is 0.0, and gates on completed.
    two_zero = lc.summary(past_zero, sub)
    assert two_zero["ratio"] == 0.0 and two_zero["criterion_met"] is False
    incomplete = dict(past_ok, completed=False)
    assert lc.summary(incomplete, sub)["criterion_met"] is False
    assert lc.sweep_summary([incomplete, sub], require_isolated=True)["criterion_met"] is False


def test_multimodal_passes_with_sub_native_baseline_in_two_bucket_and_sweep(tmp_path):
    def fake_measure(base_url, case, folder, *, timeout, model_id, idle_wait=None):
        records = int(case["id"].rsplit("-", 1)[1])
        expected = lc.expected_values(records)
        content = "Left is red, right is blue. " + " ".join(v for fields in expected.values() for v in fields.values())
        tokens = round(records * lc.TOKENS_PER_RECORD) + 196
        return rich_observation(content, tokens, image_tokens=196, case_id=case["id"]), isolated_delta(40, 280, 160)

    sweep_args = SimpleNamespace(base_url="http://127.0.0.1:8100", output=tmp_path / "sweep", model_id="Qwen3.6",
                                 lengths=(320_000, 200_000), prepend_image=True, timeout=5)
    sweep_res = lc.run(sweep_args, ready=lambda url: True, measure=fake_measure)
    assert sweep_res["criterion_met"] is True and sweep_res["visual_passed"] is True
    assert sweep_res["buckets"][0]["visual_check"]["text_exceeds_native"] is True
    assert sweep_res["buckets"][1]["visual_check"]["passed"] is True

    two_args = SimpleNamespace(base_url="http://127.0.0.1:8100", output=tmp_path / "two", model_id="Qwen3.6",
                               past_native_tokens=320_000, sub_native_tokens=200_000, lengths=None,
                               prepend_image=True, timeout=5)
    two_res = lc.run(two_args, ready=lambda url: True, measure=fake_measure)
    assert two_res["criterion_met"] is True


def test_run_forwards_idle_wait_only_in_live_mode(tmp_path):
    seen_idle = []
    sentinel = lambda *a, **kw: {}

    def spy_measure(base_url, case, folder, *, timeout, model_id, idle_wait=None):
        seen_idle.append(idle_wait)
        records = int(case["id"].rsplit("-", 1)[1])
        expected = lc.expected_values(records)
        content = " ".join(v for fields in expected.values() for v in fields.values())
        return rich_observation(content, round(records * lc.TOKENS_PER_RECORD), case_id=case["id"]), isolated_delta(40, 280, 180)

    live_args = SimpleNamespace(base_url="http://127.0.0.1:8100", output=tmp_path / "live", model_id="Qwen3.6",
                                lengths=(320_000, 200_000), prepend_image=False, timeout=5)
    lc.run(live_args, ready=lambda url: True, measure=spy_measure, idle_wait=sentinel)
    assert seen_idle == [sentinel, sentinel]

    seen_idle.clear()

    class DummyProcess:
        def __init__(self, command, *, stdout, stderr):
            self.returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

    container_args = SimpleNamespace(image="img", package=tmp_path / "pk/models/d/e/model.safetensors",
                                     publisher_keys=tmp_path / "keys.json", trust_store=tmp_path / "trust.toml",
                                     output=tmp_path / "container", model_id="ckpt", max_context_tokens=1_048_576,
                                     past_native_tokens=320_000, sub_native_tokens=200_000, port=8111, timeout=1, ready_timeout=1)
    lc.run(container_args, popen=DummyProcess, stop=lambda *a, **kw: None, ready=lambda url: True,
           measure=spy_measure, idle_wait=sentinel)
    assert seen_idle == [None, None]



