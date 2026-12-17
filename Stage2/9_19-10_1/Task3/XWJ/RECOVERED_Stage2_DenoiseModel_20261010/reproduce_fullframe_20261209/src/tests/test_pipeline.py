"""CPU contracts for source bytes, temporal fusion, export, and restart binding."""

import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pipeline as pipe


@pytest.fixture
def scene_stream(tmp_path: Path) -> tuple[dict, dict, Path, Path]:
    config = pipe.load_config(ROOT / "configs/company_19scenes.json")
    scene = copy.deepcopy(config["scenes"][0])
    scene.update(width=48, height=32, frames=200, source_relative_path="04_test/scene.raw",
                 source_size_bytes=48 * 32 * 200 * 2)
    scene["isp_spec"].update(width=48, height=32)
    scene["execution_engine"] = "resident_v3"
    config["scenes"] = [scene]
    data = tmp_path / "company"
    path = data / scene["source_relative_path"]
    path.parent.mkdir(parents=True)
    frame = np.arange(48 * 32, dtype=np.uint16).reshape(32, 48) % 400 + 600
    stream = np.stack([(frame + index) << 4 for index in range(200)])
    path.write_bytes(stream.astype("<u2").tobytes())
    return scene, config, data, path


def test_default_catalog_is_relocatable_and_records_original_engines() -> None:
    config = pipe.load_config(ROOT / "configs/company_19scenes.json")
    assert len(config["scenes"]) == 19
    assert sum(scene["sensor"] == "MIS20S1" for scene in config["scenes"]) == 9
    assert sum(scene["sensor"] == "SC465SL" for scene in config["scenes"]) == 10
    assert config["scenes"][0]["execution_engine"] == "reference_offload"
    assert all(scene["execution_engine"] == "resident_v3" for scene in config["scenes"][1:])
    assert all(not Path(scene["source_relative_path"]).is_absolute() for scene in config["scenes"])
    assert {scene["bit_shift"] for scene in config["scenes"]} == {0, 4}
    assert "/HardDisk/" not in json.dumps(config)
    assert "/Data4/" not in json.dumps(config)


@pytest.mark.parametrize("start,count", [(40, 100), (40, 1), (41, 7), (185, 3)])
def test_temporal_schedule_retains_two_neighbors_and_weight5(start: int, count: int) -> None:
    starts = pipe.temporal_starts(start, count, 200)
    for frame in range(start, start + count):
        contributors = [window for window in starts if window <= frame < window + 8]
        assert len(contributors) == 2
        assert sum(pipe.WEIGHTS[frame - window] for window in contributors) == 5
    if (start, count) == (40, 100):
        assert starts == list(range(36, 137, 4))


@pytest.mark.parametrize("start,count", [(0, 1), (3, 2), (40, 0), (196, 1)])
def test_temporal_schedule_refuses_missing_context(start: int, count: int) -> None:
    with pytest.raises(ValueError):
        pipe.temporal_starts(start, count, 200)


@pytest.mark.parametrize("shift", [0, 4])
def test_raw_channel_order_black_normalization_and_shift(shift: int) -> None:
    scene = {"bit_shift": shift, "model_black": [100, 200, 300, 400], "height": 4, "width": 4}
    code = np.array([[110, 220, 130, 240], [330, 440, 350, 460],
                     [150, 260, 170, 280], [370, 480, 390, 500]], dtype="<u2") << shift
    normalized = pipe.normalize(code, scene)
    assert normalized.dtype == np.float32
    expected_channels = [np.array([[110, 130], [150, 170]], np.float32),
                         np.array([[220, 240], [260, 280]], np.float32),
                         np.array([[330, 350], [370, 390]], np.float32),
                         np.array([[440, 460], [480, 500]], np.float32)]
    for channel, black in enumerate(scene["model_black"]):
        assert np.array_equal(normalized[channel], (expected_channels[channel] - black) / (4095 - black))
    assert np.array_equal(pipe.quantize(normalized, scene), code)


def test_temporal_fusion_is_unclamped_fp32_in_ascending_order() -> None:
    early = np.full((8, 4, 2, 2), -0.5, np.float32)
    late = np.full((8, 4, 2, 2), 1.5, np.float32)
    result = pipe.temporal_average(40, [36, 40], {36: early, 40: late})
    expected = early[4] * np.float32(4 / 5) + late[0] * np.float32(1 / 5)
    assert result.dtype == np.float32
    assert np.array_equal(result, expected)
    assert result.max() < 0
    separately_clipped = np.clip(early[4], 0, 1) * np.float32(4 / 5) + np.clip(late[0], 0, 1) * np.float32(1 / 5)
    assert not np.array_equal(result, separately_clipped)


def test_quantization_clips_only_final_prediction() -> None:
    scene = {"model_black": [100, 200, 300, 400], "bit_shift": 4, "height": 4, "width": 4}
    value = np.ones((4, 2, 2), np.float32) * 2
    value[:, 0, 0] = -1
    encoded = pipe.quantize(value, scene)
    assert (encoded[0:2, 0:2] >> 4).tolist() == [[100, 200], [300, 400]]
    assert np.all(encoded[2:, :] == 4095 << 4)
    assert not np.any(encoded & 15)


def test_source_path_refuses_escape_and_wrong_size(scene_stream: tuple, tmp_path: Path) -> None:
    scene, _, data, path = scene_stream
    assert pipe.source_path(data, scene) == path
    for relative in ("../elsewhere.raw", str(path)):
        bad = dict(scene, source_relative_path=relative)
        with pytest.raises(ValueError):
            pipe.source_path(data, bad)
    bad = dict(scene, source_size_bytes=scene["source_size_bytes"] - 2)
    with pytest.raises(ValueError):
        pipe.source_path(data, bad)
    outside = tmp_path / "outside.raw"
    outside.write_bytes(path.read_bytes())
    link = data / "escape.raw"
    link.symlink_to(outside)
    with pytest.raises(ValueError):
        pipe.source_path(data, dict(scene, source_relative_path="escape.raw"))


def test_raw_export_preserves_input_bytes(scene_stream: tuple, tmp_path: Path) -> None:
    scene, _, _, path = scene_stream
    raw = pipe.read_frame(path, scene, 40)
    output = tmp_path / "out"
    records = pipe.save_frame(scene, 40, pipe.normalize(raw, scene), path, output, None, None)
    assert len(records) == 2
    assert (output / pipe.frame_relative(scene, 40, "input", "raw")).read_bytes() == raw.tobytes()
    assert (output / pipe.frame_relative(scene, 40, "denoised", "raw")).read_bytes() == raw.tobytes()
    changed = raw.copy()
    changed[0, 0] += 16
    with pytest.raises(ValueError, match="differs"):
        pipe.write_bytes(output / pipe.frame_relative(scene, 40, "input", "raw"), changed.tobytes())


def test_actual_isp_fits100_inputs_and_renders_saved_raw(scene_stream: tuple, tmp_path: Path) -> None:
    import cv2

    scene, config, _, path = scene_stream
    core, cli = pipe.load_isp()
    output = tmp_path / "scene"
    output.mkdir()
    spec = pipe.prepare_isp(scene, output, config, {"test": "fit100"}, path, core, cli,
                            tmp_path / "cache" / "refs", lambda event, details: None)
    proof = json.loads((output / "ISP_CONFIG_USED.json").read_text())
    assert proof["reference_frame_indices"] == list(range(40, 140))
    assert abs(proof["fit_report"]["original_mean"] - 100) <= 0.5
    assert proof["input_and_denoised_share_gain"] is True
    assert proof["body_sha256"] == pipe.object_sha256({key: value for key, value in proof.items() if key != "body_sha256"})
    resumed_spec = pipe.prepare_isp(scene, output, config, {"test": "fit100"}, path, core, cli,
                                    tmp_path / "cache" / "refs", lambda event, details: None)
    assert resumed_spec == spec
    prediction = pipe.normalize(pipe.read_frame(path, scene, 40), scene)
    records = pipe.save_frame(scene, 40, prediction, path, output, core, spec)
    assert len(records) == 4
    for role in ("input", "denoised"):
        raw = np.fromfile(output / pipe.frame_relative(scene, 40, role, "raw"), "<u2").reshape(32, 48)
        expected = core.render(raw, spec, spec["exposure_multiplier"])
        rgb = cv2.cvtColor(cv2.imread(str(output / pipe.frame_relative(scene, 40, role, "png"))), cv2.COLOR_BGR2RGB)
        assert np.array_equal(rgb, expected)
    assert not (output / "_isp_reference_input").exists()


def test_missing_or_different_isp_never_uses_a_fallback(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        pipe.load_isp(tmp_path)
    (tmp_path / "isp_core.py").write_text("# some other ISP\n")
    with pytest.raises(ValueError, match="differs"):
        pipe.load_isp(tmp_path)


def test_window_cache_checks_content_and_input_binding(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import runtime.inference as runtime

    calls = []

    def forward(model: object, video: np.ndarray, **kwargs: object) -> np.ndarray:
        calls.append(1)
        return np.full((1, *video.shape), 1.5, np.float32)

    monkeypatch.setattr(runtime, "infer_video", forward)
    video = np.zeros((8, 4, 16, 16), np.float32)
    directory = tmp_path / "cache"
    result = pipe.cached_window(object(), video, directory, {"request": 1}, "cuda:0", {}, lambda *args: None)
    assert np.all(result == 1.5)
    again = pipe.cached_window(object(), video, directory, {"request": 1}, "cuda:0", {}, lambda *args: None)
    assert np.array_equal(result, again) and len(calls) == 1
    video[0, 0, 0, 0] = 0.5
    with pytest.raises(ValueError, match="binding"):
        pipe.cached_window(object(), video, directory, {"request": 1}, "cuda:0", {}, lambda *args: None)
    with pytest.raises(ValueError, match="binding"):
        pipe.cached_window(object(), np.zeros_like(video), directory, {"request": 2}, "cuda:0", {}, lambda *args: None)
    cache_path = directory / "prediction.npy"
    content = bytearray(cache_path.read_bytes())
    content[-1] ^= 1
    cache_path.write_bytes(content)
    with pytest.raises(ValueError, match="checksum"):
        pipe.cached_window(object(), np.zeros_like(video), directory, {"request": 1}, "cuda:0", {}, lambda *args: None)


def test_raw_only_scene_resume_and_reject_changed_input(monkeypatch: pytest.MonkeyPatch,
                                                        scene_stream: tuple, tmp_path: Path) -> None:
    import runtime.inference as runtime

    scene, config, data, source = scene_stream
    calls = []

    def identity(model: object, video: np.ndarray, **kwargs: object) -> np.ndarray:
        calls.append(1)
        return video[np.newaxis].copy()

    monkeypatch.setattr(runtime, "infer_video", identity)
    monkeypatch.setattr(pipe, "execution_environment", lambda device: {"torch": "test", "gpu_name": "test_gpu"})
    output = tmp_path / "result"
    engine = pipe.execution_settings(scene, None, None, 128, 65536)
    events = []
    result = pipe.run_scene(object(), scene, config, data, output, 40, 5, "cuda:0", engine,
                           lambda event, details: events.append((event, details)), raw_only=True)
    assert result["status"] == "complete_raw_only" and result["media_file_count"] == 10
    assert result["request"]["output_mode"] == "raw_only"
    assert result["isp_config_sha256"] is None
    assert len(calls) == 3
    assert [details["completed"] for event, details in events if event == "frame_complete"] == [1, 2, 3, 4, 5]
    for frame in range(40, 45):
        directory = output / scene["relative_scene"]
        saved = np.fromfile(directory / pipe.frame_relative(scene, frame, "denoised", "raw"), "<u2").reshape(32, 48)
        assert np.array_equal(saved, pipe.read_frame(source, scene, frame))
    resumed = pipe.run_scene(object(), scene, config, data, output, 40, 5, "cuda:0", engine,
                            lambda *args: None, raw_only=True)
    assert resumed == result and len(calls) == 3
    with source.open("r+b") as handle:
        handle.seek(40 * 32 * 48 * 2)
        handle.write(b"\x00\x00")
    with pytest.raises(ValueError, match="another request"):
        pipe.run_scene(object(), scene, config, data, output, 40, 5, "cuda:0", engine,
                       lambda *args: None, raw_only=True)


def test_new_receipt_will_not_claim_unrelated_existing_outputs(tmp_path: Path) -> None:
    directory = tmp_path / "scene"
    directory.mkdir()
    (directory / "unrelated.png").write_bytes(b"not ours")
    with pytest.raises(ValueError, match="Nonempty"):
        pipe.bind_request(directory / ".run_request.json", {})


def test_two_writers_cannot_claim_same_scene(tmp_path: Path) -> None:
    with pipe.scene_lock(tmp_path / "scene"):
        with pytest.raises(RuntimeError, match="Another process"):
            with pipe.scene_lock(tmp_path / "scene"):
                pass


def test_engine_defaults_preserve_actual_historical_per_scene_schedule() -> None:
    config = pipe.load_config(ROOT / "configs/company_19scenes.json")
    first = pipe.execution_settings(config["scenes"][0], None, None, 128, 65536)
    second = pipe.execution_settings(config["scenes"][1], None, None, 128, 65536)
    assert (first["engine"], first["cuda_memory_limit_gib"]) == ("reference_offload", 4)
    assert (second["engine"], second["cuda_memory_limit_gib"]) == ("resident_v3", 21)
    with pytest.raises(ValueError, match="fixed4GiB"):
        pipe.execution_settings(config["scenes"][0], None, 21, 128, 65536)


def test_check_only_uses_no_gpu_or_output_writes(monkeypatch: pytest.MonkeyPatch,
                                                scene_stream: tuple, tmp_path: Path,
                                                capsys: pytest.CaptureFixture) -> None:
    import infer

    _, config, data, _ = scene_stream
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    output = tmp_path / "out"
    calls = []
    monkeypatch.setattr(pipe, "execution_environment", lambda device: pytest.fail("check-only probed CUDA"))
    monkeypatch.setitem(sys.modules, "model_loader", SimpleNamespace(load_model=lambda path: calls.append(path)))
    monkeypatch.setattr(sys, "argv", ["infer.py", "--data-root", str(data), "--checkpoint", "fixture.pth",
                                      "--output-root", str(output), "--config", str(config_path), "--check-only"])
    infer.main()
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "cpu_checks_passed"
    assert report["gpu_inference_started"] is False and report["output_written"] is False
    assert len(calls) == 1 and not output.exists()


@pytest.mark.parametrize("field,resign", [("gain", False), ("gain", True), ("wb", True),
                                         ("reference", True), ("flags", True), ("sources", True)])
def test_isp_receipt_rejects_changed_content_even_before_first_frame(scene_stream: tuple,
                                                                   tmp_path: Path,
                                                                   field: str, resign: bool) -> None:
    scene, config, _, source = scene_stream
    core, cli = pipe.load_isp()
    directory = tmp_path / "scene"
    directory.mkdir()
    request = {"test": "isp_receipt"}
    references = tmp_path / "references"
    pipe.prepare_isp(scene, directory, config, request, source, core, cli, references, lambda *args: None)
    receipt = directory / "ISP_CONFIG_USED.json"
    saved = json.loads(receipt.read_text())
    if field == "gain":
        saved["spec"]["exposure_multiplier"] *= 1.1
    elif field == "wb":
        saved["spec"]["wb_gains_rgb"][0] *= 1.1
    elif field == "reference":
        saved["reference_frame_indices"][0] = 39
    elif field == "flags":
        saved["input_and_denoised_share_gain"] = False
    elif field == "sources":
        saved["fit_report"]["source_sha256"][0]["sha256"] = "0" * 64
    if resign:
        saved["body_sha256"] = pipe.object_sha256({key: value for key, value in saved.items() if key != "body_sha256"})
    receipt.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="ISP"):
        pipe.prepare_isp(scene, directory, config, request, source, core, cli, references, lambda *args: None)


@pytest.mark.parametrize("changed", ["torch", "gpu_name", "gpu_compute_capability"])
def test_environment_changes_cannot_reuse_completed_media_or_cache(monkeypatch: pytest.MonkeyPatch,
                                                                  scene_stream: tuple,
                                                                  tmp_path: Path, changed: str) -> None:
    import runtime.inference as runtime

    scene, config, data, _ = scene_stream
    environment = {"torch": "2.5.1", "gpu_name": "4090", "gpu_compute_capability": [8, 9]}
    monkeypatch.setattr(pipe, "execution_environment", lambda device: copy.deepcopy(environment))
    monkeypatch.setattr(runtime, "infer_video", lambda model, video, **kwargs: video[None].copy())
    output = tmp_path / "result"
    engine = pipe.execution_settings(scene, None, None, 128, 65536)
    result = pipe.run_scene(object(), scene, config, data, output, 40, 1, "cuda:0", engine,
                           lambda *args: None, raw_only=True)
    assert result["request"]["execution_environment"] == environment
    environment[changed] = "another version/device"
    with pytest.raises(ValueError, match="another request"):
        pipe.run_scene(object(), scene, config, data, output, 40, 1, "cuda:0", engine,
                       lambda *args: None, raw_only=True)


def test_code_hash_excludes_virtualenv_results_tests_but_binds_delivered_modules(monkeypatch: pytest.MonkeyPatch,
                                                                               tmp_path: Path) -> None:
    monkeypatch.setattr(pipe, "ROOT", tmp_path)
    for relative in ("infer.py", "pipeline.py", "model/architecture.py", "runtime/inference.py",
                     "isp/isp_core.py", "tools/compare_window.py"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# delivered source\n")
    before = pipe.package_code_sha256()
    for relative in (".venv/lib/site-packages/package.py", "results/analysis.py", "src/tests/test_local.py"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# unrelated local file\n")
    assert pipe.package_code_sha256() == before
    (tmp_path / "pipeline.py").write_text("# changed pipeline\n")
    pipeline_changed = pipe.package_code_sha256()
    assert pipeline_changed != before
    (tmp_path / "model/architecture.py").write_text("# changed architecture\n")
    assert pipe.package_code_sha256() != pipeline_changed


def test_progress_throttles_chunks_but_preserves_boundaries(monkeypatch: pytest.MonkeyPatch,
                                                          capsys: pytest.CaptureFixture) -> None:
    import infer

    ticks = iter([0.0, 0.1, 4.9, 5.0])
    monkeypatch.setattr(infer.time, "monotonic", lambda: next(ticks))
    progress = infer.make_progress()
    for _ in range(4):
        progress("engine_progress", {"engine": {"event": "attention_chunk"}})
    for name in ("phase_start", "phase_complete", "resident_forward_complete"):
        progress("engine_progress", {"engine": {"event": name}})
    progress("frame_complete", {"frame": 40})
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(records) == 6
    assert [record.get("engine", {}).get("event") for record in records[:2]] == ["attention_chunk"] * 2
    assert records[-1]["event"] == "frame_complete"
