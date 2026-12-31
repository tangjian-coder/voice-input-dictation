"""Unit tests for dictate.py (offline: no mic, no network, no project logs)."""

from __future__ import annotations

import ctypes
import io
import sys
import threading
import time
import types
import wave
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import Mock

import numpy as np
import pytest
import requests

import dictate
from dictate import (
    _PILL_H,
    _SHADOW_PAD,
    DEFAULT_CONFIG,
    AppConfig,
    DictationApp,
    Overlay,
    backend_badge,
    build_dib_info,
    build_pill_base,
    build_wav_bytes,
    estimate_text_px,
    extract_local_text,
    extract_text,
    fit_preview_text,
    is_stale_overlay_action,
    load_config,
    normalize_punctuation,
    pill_width_for_text,
    prepare_text_units,
    render_frame_image,
    restore_local_punctuation,
    rounded_rect_points,
    to_premultiplied_bgra,
    transcribe_wav,
    type_text,
    validate_config,
)


def make_cfg(**overrides: Any) -> AppConfig:
    merged: dict[str, Any] = dict(DEFAULT_CONFIG)
    merged["backend"] = "cloud"
    merged.update(overrides)
    return validate_config(merged)


def _close_session(app: Any) -> None:
    if app.session is not None:
        app.session.close()


@pytest.fixture(autouse=True)
def _reset_preload_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dictate, "_preload_started", False)
    monkeypatch.setattr(dictate, "_preload_done", threading.Event())
    monkeypatch.setattr(dictate, "_scans_resolved", False)


class _ExitSentinel(BaseException):
    def __init__(self, code: int) -> None:
        self.code = code


class TestExtractText:
    def test_plain_string_stripped(self) -> None:
        payload = {"choices": [{"message": {"content": "  你好，API。 "}}]}
        assert extract_text(payload) == "你好，API。"

    def test_none_content_returns_empty(self) -> None:
        payload = {"choices": [{"message": {"content": None}}]}
        assert extract_text(payload) == ""

    def test_list_of_parts_skips_non_string_text(self) -> None:
        payload = {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"text": "你好"},
                            {"text": None},
                            {"text": 42},
                            {"text": "世界"},
                        ]
                    }
                }
            ]
        }
        assert extract_text(payload) == "你好世界"

    @pytest.mark.parametrize(
        "payload",
        [
            None,
            [],
            "str",
            {},
            {"choices": []},
            {"choices": "abc"},
            {"choices": {"a": 1}},
            {"choices": [None]},
            {"choices": ["x"]},
            {"choices": [{"message": "text"}]},
            {"choices": [{"message": {"content": 123}}]},
        ],
    )
    def test_malformed_payload_raises_value_error(self, payload: Any) -> None:
        with pytest.raises(ValueError):
            extract_text(payload)


class TestOverlayTextLayout:
    def test_estimate_wider_for_cjk_than_ascii(self) -> None:
        assert estimate_text_px("你好世界") > estimate_text_px("abcd")

    def test_fit_preview_text_truncates_long_input(self) -> None:
        long_text = "测试" * 200
        fitted = fit_preview_text(long_text)
        assert fitted.endswith("...")
        assert estimate_text_px(fitted) <= 504

    def test_pill_width_clamped(self) -> None:
        assert pill_width_for_text("短") >= 236
        assert pill_width_for_text("很长" * 300) <= 640

    def test_badge_widens_pill_and_labels_backend(self) -> None:
        text = "很长的测试文本内容"
        assert pill_width_for_text(text, "本地") > pill_width_for_text(text)
        assert backend_badge("local")[0] == "本地"
        assert backend_badge("cloud")[0] == "云端"
        assert backend_badge("cloud_fallback")[0] == "回退云端"
        assert backend_badge("unknown")[0] == "本地"

    def test_pill_base_with_badge_renders(self) -> None:
        w = pill_width_for_text("测试", "本地")
        base = build_pill_base(
            w,
            "测试",
            (24, 24, 27),
            badge="本地",
            badge_fg=(21, 128, 61),
            badge_bg=(230, 247, 235),
        )
        assert base.size == ((w + _SHADOW_PAD * 2) * 2, (_PILL_H + _SHADOW_PAD * 2) * 2)

    def test_overlay_posts_backend_with_message(self) -> None:
        overlay = Overlay([0.0])
        overlay.set_backend("cloud")
        overlay.post("preview", "hi", seq=2)
        action, text, seq, backend = overlay.q.get_nowait()
        assert (action, text, seq, backend) == ("preview", "hi", 2, "cloud")

    def test_overlay_backend_is_bound_per_sequence(self) -> None:
        overlay = Overlay([0.0])
        overlay.set_backend("local", seq=2)
        overlay.set_backend("cloud_fallback", seq=1)
        overlay.post("preview", "old", seq=1)
        overlay.post("recording", "", seq=2)
        assert overlay.q.get_nowait() == ("preview", "old", 1, "cloud_fallback")
        assert overlay.q.get_nowait() == ("recording", "", 2, "local")

    def test_overlay_backend_seq_cache_is_bounded(self) -> None:
        overlay = Overlay([0.0])
        for seq in range(100):
            overlay.set_backend("local", seq=seq)
        assert len(overlay._backend_by_seq) <= 64
        assert 99 in overlay._backend_by_seq


class TestPillRendering:
    def test_base_and_frame_size_and_format(self) -> None:
        w = 260
        base = build_pill_base(w, "正在聆听...", (63, 63, 70))
        frame = render_frame_image(base, [4.0] * 11, (110, 116, 130))
        assert base.size == ((w + _SHADOW_PAD * 2) * 2, (_PILL_H + _SHADOW_PAD * 2) * 2)
        assert frame.size == (w + _SHADOW_PAD * 2, _PILL_H + _SHADOW_PAD * 2)

    def test_dib_info_written_into_header_memory(self) -> None:
        bi = build_dib_info(300, 80)
        raw = bytes(bi.bmiHeader)
        assert int.from_bytes(raw[4:8], "little") == 300
        assert int.from_bytes(raw[8:12], "little", signed=True) == -80
        assert int.from_bytes(raw[14:16], "little") == 32

    def test_premultiplied_bgra_order_and_scaling(self) -> None:
        from PIL import Image

        img = Image.new("RGBA", (1, 1), (255, 0, 0, 128))
        raw = to_premultiplied_bgra(img)
        assert len(raw) == 4
        b, g, r, a = raw
        assert b == 0 and g == 0 and a == 128 and abs(r - 128) <= 1


class TestConfigValidation:
    def test_missing_file_returns_defaults(self, tmp_path: Path) -> None:
        cfg = load_config(tmp_path / "missing.json")
        assert cfg["hotkey"] == "f4"
        assert cfg["backend"] == "local"
        assert cfg["fallback_to_cloud"] is True
        assert "api_key" not in cfg

    def test_unknown_key_rejected(self) -> None:
        with pytest.raises(ValueError, match="Unknown config keys"):
            make_cfg(hot_key="f5")

    @pytest.mark.parametrize(
        "bad",
        [
            {"sample_rate": 0},
            {"sample_rate": "16000"},
            {"sample_rate": True},
            {"max_seconds": "abc"},
            {"max_seconds": 0},
            {"language": "fr"},
            {"hotkey": ""},
            {"hotkey": "q"},
            {"hotkey": "r"},
            {"quit_hotkey": "ctrl+alt+x"},
            {"max_seconds": float("nan")},
            {"max_seconds": float("inf")},
            {"device": "1"},
            {"backend": "other"},
            {"local_endpoint": "ftp://localhost/x"},
            {"local_endpoint": ""},
            {"local_model": " "},
            {"local_wsl_distro": ""},
            {"fallback_to_cloud": "yes"},
            {"fallback_to_cloud": 1},
            {"local_autostart": "yes"},
            {"local_autostart": 0},
        ],
    )
    def test_invalid_types_rejected(self, bad: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            make_cfg(**bad)


class TestWavAndTextPrep:
    def test_wav_roundtrip(self) -> None:
        samples = np.arange(1600, dtype=np.int16).reshape(-1, 1)
        raw = build_wav_bytes(samples, 16000)
        with wave.open(io.BytesIO(raw), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 16000
            assert wf.getnframes() == 1600

    def test_prepare_text_units_strips_newlines_and_handles_surrogate(self) -> None:
        assert prepare_text_units(" a\nb\t") == [ord("a"), ord(" "), ord("b")]
        units = prepare_text_units("\U0001f600")  # emoji -> surrogate pair
        assert len(units) == 2

    def test_rounded_rect_bounds_and_symmetry(self) -> None:
        pts = rounded_rect_points(2, 2, 380, 70, 22)
        assert len(pts) == 24
        assert pts[0] == 24 and pts[1] == 2
        xs, ys = pts[0::2], pts[1::2]
        assert min(xs) >= 2 and max(xs) <= 380
        assert min(ys) >= 2 and max(ys) <= 70


class TestNormalizePunctuation:
    def test_inner_periods_comma_trailing_period_kept(self) -> None:
        assert (
            normalize_punctuation("今天试一下。看看效果。最后一句。")
            == "今天试一下，看看效果，最后一句。"
        )

    def test_only_trailing_period_kept(self) -> None:
        assert normalize_punctuation("就一句话。") == "就一句话。"

    def test_question_and_exclamation_inner_comma_final_kept(self) -> None:
        assert normalize_punctuation("你好吗\uff1f") == "你好吗\uff1f"
        assert normalize_punctuation("今天真棒\uff01") == "今天真棒\uff01"
        assert (
            normalize_punctuation("你说什么\uff1f我没听清。再说一遍\uff01")
            == "你说什么，我没听清，再说一遍\uff01"
        )

    def test_middle_period_without_trailing_becomes_comma(self) -> None:
        assert normalize_punctuation("前半句。后半句没完") == "前半句，后半句没完"
        assert normalize_punctuation("前半句。后半句没完\uff1f") == (
            "前半句，后半句没完\uff1f"
        )

    def test_closing_quote_keeps_inner_final_mark(self) -> None:
        assert normalize_punctuation("“你好。世界。”") == "“你好，世界。”"
        assert normalize_punctuation("“你好吗\uff1f”") == "“你好吗\uff1f”"

    def test_ascii_dot_bang_question_untouched(self) -> None:
        assert normalize_punctuation("3.14 is pi! 真的。对吧?!") == (
            "3.14 is pi! 真的，对吧?!"
        )

    def test_single_mark_kept_and_empty_unchanged(self) -> None:
        assert normalize_punctuation("。") == "。"
        assert normalize_punctuation("\uff1f") == "\uff1f"
        assert normalize_punctuation("") == ""
        assert normalize_punctuation("没有标点") == "没有标点"

    def test_consecutive_marks_collapse_to_single_comma(self) -> None:
        assert normalize_punctuation("第一句。。第二句。") == "第一句，第二句。"
        assert normalize_punctuation("你说什么\uff1f\uff01我没听清。") == (
            "你说什么，我没听清。"
        )
        assert normalize_punctuation("前半句。，后半句。") == "前半句，后半句。"

    def test_square_bracket_closers_keep_inner_final_mark(self) -> None:
        assert normalize_punctuation("重点[说明。]") == "重点[说明。]"
        assert normalize_punctuation("\uff3b说明。\uff3d") == "\uff3b说明。\uff3d"


class TestRestoreLocalPunctuation:
    def _reset_cache(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(dictate, "_punctuator_cache", None)
        monkeypatch.setattr(dictate, "_punctuator_fail_cache", None)

    def test_disabled_returns_text_unchanged(self) -> None:
        cfg = make_cfg(local_punctuation_restore=False)
        assert restore_local_punctuation("今天试一下看看效果", cfg) == (
            "今天试一下看看效果"
        )

    def test_english_and_non_cjk_auto_skip_loader(self) -> None:
        loader = Mock()
        cfg_en = make_cfg(
            language="en",
            local_punctuation_restore=True,
            local_punctuation_model=r"C:\fake\model.onnx",
        )
        cfg_auto = {**cfg_en, "language": "auto"}
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(dictate, "_get_local_punctuator", loader)
            assert restore_local_punctuation("hello world", cfg_en) == "hello world"
            assert restore_local_punctuation("hello world", cfg_auto) == (
                "hello world"
            )
        loader.assert_not_called()

    def test_restored_output_works_with_normalize_punctuation(self) -> None:
        class _FakePunct:
            def add_punctuation(self, text: str) -> str:
                return "我们今天讨论三个议题。首先是产品发布。最后是团队建设。"

        cfg = make_cfg(
            local_punctuation_restore=True,
            local_punctuation_model=r"C:\fake\model.onnx",
        )
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(dictate, "_get_local_punctuator", lambda _p: _FakePunct())
            out = restore_local_punctuation("我们今天讨论三个议题", cfg)
        assert normalize_punctuation(out) == (
            "我们今天讨论三个议题，首先是产品发布，最后是团队建设。"
        )

    def test_tags_stripped_and_empty_input_short_circuits(self) -> None:
        class _FakePunct:
            def add_punctuation(self, text: str) -> str:
                assert "<" not in text
                return text + "。"

        cfg = make_cfg(
            local_punctuation_restore=True,
            local_punctuation_model=r"C:\fake\model.onnx",
        )
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(dictate, "_get_local_punctuator", lambda _p: _FakePunct())
            assert restore_local_punctuation("嗯 <noise> 好的<comma>知道了", cfg) == (
                "嗯 好的 知道了。"
            )
        assert restore_local_punctuation("<noise>", cfg) == ""

    def test_model_failure_falls_back_to_original_text(self) -> None:
        def _boom(_p: str) -> Any:
            raise RuntimeError("missing model")

        cfg = make_cfg(
            local_punctuation_restore=True,
            local_punctuation_model=r"C:\fake\missing.onnx",
        )
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(dictate, "_get_local_punctuator", _boom)
            assert restore_local_punctuation("测试<noise>文本", cfg) == (
                "测试<noise>文本"
            )

    def test_inference_failure_returns_original_text(self) -> None:
        class _BadPunct:
            def add_punctuation(self, text: str) -> str:
                raise RuntimeError("inference failed")

        cfg = make_cfg(
            local_punctuation_restore=True,
            local_punctuation_model=r"C:\fake\model.onnx",
        )
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(dictate, "_get_local_punctuator", lambda _p: _BadPunct())
            assert restore_local_punctuation("测试文本", cfg) == "测试文本"

    def test_loader_strips_path_and_negative_cache_cooldown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._reset_cache(monkeypatch)
        attempts: list[str] = []

        class _Cfg:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        class _Punct:
            def __init__(self, cfg: Any) -> None:
                self.cfg = cfg

            def add_punctuation(self, text: str) -> str:
                return text + "。"

        fake_mod = types.SimpleNamespace(
            OfflinePunctuationModelConfig=_Cfg,
            OfflinePunctuationConfig=_Cfg,
            OfflinePunctuation=_Punct,
        )

        class _BrokenOffline:
            def __init__(self, cfg: Any) -> None:
                attempts.append(str(cfg))
                raise RuntimeError("bad path")

        fake_mod.OfflinePunctuation = _BrokenOffline
        monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_mod)
        model_path = "  " + r"C:\fake\model.onnx" + "  "

        p1 = dictate._get_local_punctuator
        with pytest.raises(RuntimeError, match="failed to load"):
            p1(model_path)
        assert dictate._punctuator_fail_cache is not None
        assert dictate._punctuator_fail_cache[0] == r"C:\fake\model.onnx"

        # Second attempt in cooldown raises cooldown without retrying construction.
        with pytest.raises(dictate._PunctuatorCooldown):
            p1(r"C:\fake\model.onnx")
        assert len(attempts) == 1

        # After cooldown expires, a new attempt is allowed and clears failure cache.
        monkeypatch.setattr(
            dictate,
            "_punctuator_fail_cache",
            (r"C:\fake\model.onnx", time.monotonic() - 120.0),
        )
        fake_mod.OfflinePunctuation = _Punct
        ok = p1(r"C:\fake\model.onnx ")
        assert ok.add_punctuation("你好") == "你好。"
        assert dictate._punctuator_fail_cache is None

    def test_cancel_check_exception_propagates_outside_try(self) -> None:
        def _cancel() -> None:
            raise dictate._ASRCancelled

        cfg = make_cfg(
            local_punctuation_restore=True,
            local_punctuation_model=r"C:\fake\model.onnx",
        )
        loader = Mock()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(dictate, "_get_local_punctuator", loader)
            with pytest.raises(dictate._ASRCancelled):
                restore_local_punctuation("中文内容", cfg, check_cancel=_cancel)
        loader.assert_not_called()

    @pytest.mark.parametrize("bad_value", [None, 1, [], {}])
    @pytest.mark.parametrize("enabled", [True, False])
    def test_validate_rejects_non_str_model_path(
        self, bad_value: Any, enabled: bool
    ) -> None:
        with pytest.raises(ValueError, match="local_punctuation_model"):
            make_cfg(
                local_punctuation_restore=enabled,
                local_punctuation_model=bad_value,
            )

    def test_validate_model_path_blank_rules(self) -> None:
        with pytest.raises(ValueError, match="local_punctuation_model"):
            make_cfg(local_punctuation_restore=True, local_punctuation_model="   ")
        assert make_cfg(
            local_punctuation_restore=False, local_punctuation_model="   "
        )["local_punctuation_model"] == "   "
        assert make_cfg().get("local_punctuation_restore") is False


class TestLocalPunctuationIntegration:
    def test_transcribe_local_restores_then_normalizes_one_http(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _FakePunct:
            def add_punctuation(self, text: str) -> str:
                return "第一句。第二句。"

        monkeypatch.setattr(dictate, "_get_local_punctuator", lambda _p: _FakePunct())
        session = Mock(spec=requests.Session)
        resp = Mock()
        resp.status_code = 200
        resp.json.return_value = {"text": "第一句第二句"}
        session.post.return_value = resp
        cfg = make_cfg(
            backend="local",
            language="zh",
            local_punctuation_restore=True,
            local_punctuation_model=r"C:\fake\model.onnx",
        )
        out = dictate.transcribe_local_wav(b"w", cfg, session)
        assert out == "第一句，第二句。"
        assert session.post.call_count == 1
        assert resp.close.called

    def test_restore_failure_does_not_trigger_cloud_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _boom(_p: str) -> Any:
            raise RuntimeError("load failed")

        monkeypatch.setattr(dictate, "_get_local_punctuator", _boom)
        session = Mock(spec=requests.Session)
        resp = Mock()
        resp.status_code = 200
        resp.json.return_value = {"text": "本地原文"}
        session.post.return_value = resp
        cfg = make_cfg(
            backend="local",
            language="zh",
            fallback_to_cloud=True,
            local_punctuation_restore=True,
            local_punctuation_model=r"C:\fake\missing.onnx",
        )
        assert transcribe_wav(b"w", cfg, session) == "本地原文"
        assert session.post.call_count == 1

    def test_cloud_result_not_reprocessed_by_local_restore(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        loader = Mock()
        monkeypatch.setattr(dictate, "_get_local_punctuator", loader)
        cfg = make_cfg(
            backend="cloud",
            language="zh",
            local_punctuation_restore=True,
            local_punctuation_model=r"C:\fake\model.onnx",
        )
        fake_cloud = Mock(return_value="云。端。结果")
        monkeypatch.setattr(dictate, "transcribe_cloud_wav", fake_cloud)
        out = transcribe_wav(b"w", cfg, Mock(spec=requests.Session))
        assert out == "云。端。结果"
        loader.assert_not_called()

    def test_run_local_service_script_rejects_non_default_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        popen = Mock()
        monkeypatch.setattr(dictate.subprocess, "Popen", popen)
        cfg = make_cfg(local_model="SomeOtherASR")
        assert dictate._run_local_service_script(cfg) is False
        popen.assert_not_called()

    def test_self_test_with_autostart_false_does_not_launch_script(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dictate, "_local_asr_ready", Mock(return_value=False))
        ensure = Mock(return_value=True)
        monkeypatch.setattr(dictate, "_ensure_local_service", ensure)
        cfg = make_cfg(backend="local", local_autostart=False)
        assert dictate.self_test(cfg) == 1
        ensure.assert_not_called()

        monkeypatch.setattr(dictate, "_local_asr_ready", Mock(return_value=True))
        warmup = Mock(return_value=True)
        monkeypatch.setattr(dictate, "_warmup_local_asr", warmup)
        monkeypatch.setattr(dictate, "transcribe_wav", Mock(return_value="ok"))
        assert dictate.self_test(cfg) == 0
        ensure.assert_not_called()
        warmup.assert_called_once()

    def test_cooldown_via_restore_skips_repeat_warnings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dictate, "_punctuator_cache", None)
        monkeypatch.setattr(
            dictate,
            "_punctuator_fail_cache",
            (r"C:\fake\missing.onnx", time.monotonic()),
        )
        warn = Mock()
        monkeypatch.setattr(dictate.logger, "warning", warn)
        cfg = make_cfg(
            local_punctuation_restore=True,
            local_punctuation_model=r"C:\fake\missing.onnx",
        )
        assert restore_local_punctuation("冷却期文本", cfg) == "冷却期文本"
        warn.assert_not_called()

    def test_cancel_after_loader_and_after_inference_propagates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _P:
            def add_punctuation(self, text: str) -> str:
                return "标点。"

        calls: list[int] = []

        def _cancel() -> None:
            calls.append(1)
            if len(calls) == 2:
                raise dictate._ASRCancelled

        monkeypatch.setattr(dictate, "_get_local_punctuator", lambda _p: _P())
        cfg = make_cfg(
            local_punctuation_restore=True,
            local_punctuation_model=r"C:\fake\model.onnx",
        )
        with pytest.raises(dictate._ASRCancelled):
            restore_local_punctuation("中文文本", cfg, check_cancel=_cancel)
        assert len(calls) == 2

        calls.clear()

        def _cancel_third() -> None:
            calls.append(1)
            if len(calls) == 3:
                raise dictate._ASRCancelled

        with pytest.raises(dictate._ASRCancelled):
            restore_local_punctuation("中文文本", cfg, check_cancel=_cancel_third)
        assert len(calls) == 3


class _FakeCancelEvent(threading.Event):
    def __init__(self, is_set: bool = False, on_wait: bool = False) -> None:
        super().__init__()
        self._is_set_flag = is_set
        self._on_wait = on_wait
        self.waits: list[float] = []

    def is_set(self) -> bool:
        return self._is_set_flag

    def wait(self, timeout: float | None = None) -> bool:
        self.waits.append(float(timeout or 0.0))
        return self._on_wait


class _FakeTimer:
    instances: ClassVar[list[_FakeTimer]] = []

    def __init__(self, interval: float, func: Any, args: tuple = ()) -> None:
        self.interval = interval
        self.func = func
        self.args = args
        self.daemon = False
        self.started = False
        self.cancelled = False
        _FakeTimer.instances.append(self)

    def start(self) -> None:
        self.started = True

    def cancel(self) -> None:
        self.cancelled = True


class TestTranscribeWavOffline:
    def _fake_resp(
        self, status: int = 200, payload: Any = None, text: str = ""
    ) -> Mock:
        r = Mock()
        r.status_code = status
        r.text = text
        r.json.return_value = payload if payload is not None else {}
        return r

    def test_missing_key_raises_before_http(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CLOUD_ASR_API_KEY", raising=False)
        session = Mock(spec=requests.Session)
        with pytest.raises(RuntimeError, match="CLOUD_ASR_API_KEY"):
            transcribe_wav(b"wav", make_cfg(), session)
        session.post.assert_not_called()

    def test_success_payload_and_auth_header(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CLOUD_ASR_API_KEY", "sk-test-secret")
        session = Mock(spec=requests.Session)
        session.post.return_value = self._fake_resp(
            200, payload={"choices": [{"message": {"content": "结果"}}]}
        )
        out = transcribe_wav(b"wavbytes", make_cfg(language="zh"), session)
        assert out == "结果"
        kwargs = session.post.call_args.kwargs
        assert kwargs["headers"]["Authorization"] == "Bearer sk-test-secret"
        assert kwargs["json"]["asr_options"] == {"language": "zh"}
        assert kwargs["json"]["messages"][0]["content"][0]["input_audio"][
            "data"
        ].startswith("data:audio/wav;base64,")

    def test_transcribe_normalizes_punctuation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CLOUD_ASR_API_KEY", "sk-test-secret")
        session = Mock(spec=requests.Session)
        session.post.return_value = self._fake_resp(
            200, payload={"choices": [{"message": {"content": "第一句。第二句\uff1f"}}]}
        )
        assert transcribe_wav(b"w", make_cfg(), session) == "第一句，第二句\uff1f"

    def test_503_retried_then_success(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CLOUD_ASR_API_KEY", "sk-test-secret")
        monkeypatch.setattr(dictate.time, "sleep", lambda _: None)
        session = Mock(spec=requests.Session)
        ok = self._fake_resp(200, payload={"choices": [{"message": {"content": "OK"}}]})
        session.post.side_effect = [self._fake_resp(503, text="busy"), ok]
        assert transcribe_wav(b"w", make_cfg(), session) == "OK"
        assert session.post.call_count == 2
        assert session.post.call_args.kwargs["timeout"] == (5, 15)
        ids = [
            c.kwargs["headers"]["X-Model-Request-Id"]
            for c in session.post.call_args_list
        ]
        assert ids[0] == ids[1]  # retries share the same request ID

    def test_408_retried_with_retry_after_and_closes_response(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CLOUD_ASR_API_KEY", "sk-test-secret")
        session = Mock(spec=requests.Session)
        r408 = self._fake_resp(408, text="timeout")
        r408.headers = {"Retry-After": "30"}
        ok = self._fake_resp(200, payload={"choices": [{"message": {"content": "好"}}]})
        session.post.side_effect = [r408, ok]
        ev = _FakeCancelEvent()
        assert transcribe_wav(b"w", make_cfg(), session, cancel_event=ev) == "好"
        assert ev.waits == [5.0]
        assert r408.close.called

    def test_chunked_encoding_error_retried(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CLOUD_ASR_API_KEY", "sk-test-secret")
        monkeypatch.setattr(dictate.time, "sleep", lambda _: None)
        session = Mock(spec=requests.Session)
        ok = self._fake_resp(200, payload={"choices": [{"message": {"content": "OK"}}]})
        session.post.side_effect = [requests.exceptions.ChunkedEncodingError("cut"), ok]
        assert transcribe_wav(b"w", make_cfg(), session) == "OK"
        assert session.post.call_count == 2

    def test_cancel_before_request_and_during_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CLOUD_ASR_API_KEY", "sk-test-secret")
        session = Mock(spec=requests.Session)
        with pytest.raises(dictate._ASRCancelled):
            transcribe_wav(
                b"w", make_cfg(), session, cancel_event=_FakeCancelEvent(is_set=True)
            )
        session.post.assert_not_called()

        r503 = self._fake_resp(503, text="busy")
        r503.headers = {}
        session.post.side_effect = [r503]
        with pytest.raises(dictate._ASRCancelled):
            transcribe_wav(
                b"w", make_cfg(), session, cancel_event=_FakeCancelEvent(on_wait=True)
            )
        assert session.post.call_count == 1
        assert r503.close.called

    def test_cancel_check_stops_retry_wait(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CLOUD_ASR_API_KEY", "sk-test-secret")
        session = Mock(spec=requests.Session)
        r503 = self._fake_resp(503, text="busy")
        r503.headers = {}
        session.post.return_value = r503
        calls = {"n": 0}

        def cancel_check() -> bool:
            calls["n"] += 1
            return calls["n"] >= 3

        with pytest.raises(dictate._ASRCancelled):
            transcribe_wav(b"w", make_cfg(), session, cancel_check=cancel_check)
        assert session.post.call_count == 1
        assert r503.close.called

    def test_retry_total_budget_exceeded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CLOUD_ASR_API_KEY", "sk-test-secret")
        monkeypatch.setattr(dictate.time, "sleep", lambda _: None)
        monkeypatch.setattr(dictate, "_ASR_RETRY_BUDGET_SECONDS", 0.0)
        session = Mock(spec=requests.Session)
        r503 = self._fake_resp(503, text="busy")
        r503.headers = {}
        session.post.return_value = r503
        with pytest.raises(RuntimeError, match="time budget"):
            transcribe_wav(b"w", make_cfg(), session)
        assert session.post.call_count == 1

    def test_400_not_retried_and_secret_masked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CLOUD_ASR_API_KEY", "sk-test-secret")
        session = Mock(spec=requests.Session)
        session.post.return_value = self._fake_resp(
            400, text="bad\nsk-test-secret echoed"
        )
        with pytest.raises(RuntimeError) as ei:
            transcribe_wav(b"w", make_cfg(), session)
        msg = str(ei.value)
        assert "sk-test-secret" not in msg
        assert "***" in msg and "\n" not in msg
        assert session.post.call_count == 1


class TestLocalASROffline:
    def _fake_resp(
        self, status: int = 200, payload: Any = None, text: str = ""
    ) -> Mock:
        r = Mock()
        r.status_code = status
        r.text = text
        r.json.return_value = payload if payload is not None else {}
        return r

    def test_extract_local_text_valid_and_malformed(self) -> None:
        assert extract_local_text({"text": "  你好。 "}) == "你好。"
        for bad in (None, [], {}, {"text": 123}, {"text": None}):
            with pytest.raises(ValueError):
                extract_local_text(bad)

    def test_local_success_multipart_and_punctuation(self) -> None:
        session = Mock(spec=requests.Session)
        resp = self._fake_resp(200, {"text": "第一句。第二句\uff1f"})
        session.post.return_value = resp
        cfg = make_cfg(backend="local", language="zh")
        sink: list[str] = []
        out = transcribe_wav(b"wavbytes", cfg, session, backend_sink=sink)
        assert out == "第一句，第二句\uff1f"
        assert sink == ["local"]
        assert session.post.call_count == 1
        args, kwargs = session.post.call_args
        assert args[0] == cfg["local_endpoint"]
        assert kwargs["files"]["file"][0] == "audio.wav"
        assert kwargs["files"]["file"][1] == b"wavbytes"
        assert kwargs["data"] == {
            "model": "Qwen3-ASR-1.7B",
            "response_format": "json",
            "language": "zh",
        }
        assert kwargs["timeout"] == dictate._LOCAL_ASR_TIMEOUT
        assert resp.close.called

    def test_local_auto_omits_language(self) -> None:
        session = Mock(spec=requests.Session)
        session.post.return_value = self._fake_resp(200, {"text": "ok"})
        cfg = make_cfg(backend="local", language="auto")
        assert transcribe_wav(b"w", cfg, session) == "ok"
        assert "language" not in session.post.call_args.kwargs["data"]

    def test_local_connection_failure_falls_back_to_cloud(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CLOUD_ASR_API_KEY", "sk-test-secret")
        session = Mock(spec=requests.Session)
        cloud = self._fake_resp(200, {"choices": [{"message": {"content": "云端"}}]})
        session.post.side_effect = [requests.ConnectionError("down"), cloud]
        sink: list[str] = []
        out = transcribe_wav(
            b"w", make_cfg(backend="local"), session, backend_sink=sink
        )
        assert out == "云端"
        assert sink == ["cloud_fallback"]
        assert session.post.call_count == 2
        local_kwargs = session.post.call_args_list[0].kwargs
        cloud_kwargs = session.post.call_args_list[1].kwargs
        assert "files" in local_kwargs
        assert "json" in cloud_kwargs

    def test_local_http_error_falls_back_to_cloud(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CLOUD_ASR_API_KEY", "sk-test-secret")
        session = Mock(spec=requests.Session)
        bad = self._fake_resp(503, text="busy")
        cloud = self._fake_resp(200, {"choices": [{"message": {"content": "好"}}]})
        session.post.side_effect = [bad, cloud]
        sink: list[str] = []
        assert (
            transcribe_wav(b"w", make_cfg(backend="local"), session, backend_sink=sink)
            == "好"
        )
        assert sink == ["cloud_fallback"]
        assert bad.close.called

    def test_cloud_backend_records_sink(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CLOUD_ASR_API_KEY", "sk-test-secret")
        session = Mock(spec=requests.Session)
        session.post.return_value = self._fake_resp(
            200, {"choices": [{"message": {"content": "云端"}}]}
        )
        sink: list[str] = []
        out = transcribe_wav(b"w", make_cfg(), session, backend_sink=sink)
        assert out == "云端"
        assert sink == ["cloud"]

    def test_local_failure_without_fallback_raises(self) -> None:
        session = Mock(spec=requests.Session)
        session.post.side_effect = requests.ConnectionError("down")
        cfg = make_cfg(backend="local", fallback_to_cloud=False)
        with pytest.raises(requests.ConnectionError):
            transcribe_wav(b"w", cfg, session)
        assert session.post.call_count == 1

    def test_local_cancel_before_post(self) -> None:
        session = Mock(spec=requests.Session)
        with pytest.raises(dictate._ASRCancelled):
            transcribe_wav(
                b"w",
                make_cfg(backend="local", fallback_to_cloud=False),
                session,
                cancel_event=_FakeCancelEvent(is_set=True),
            )
        session.post.assert_not_called()

    def test_local_http_error_closes_response(self) -> None:
        session = Mock(spec=requests.Session)
        bad = self._fake_resp(400, text="bad")
        session.post.return_value = bad
        cfg = make_cfg(backend="local", fallback_to_cloud=False)
        with pytest.raises(RuntimeError, match="Local HTTP 400"):
            transcribe_wav(b"w", cfg, session)
        assert bad.close.called

    def test_health_url_and_wsl_path(self) -> None:
        assert (
            dictate._local_health_url("http://127.0.0.1:18000/v1/audio/transcriptions")
            == "http://127.0.0.1:18000/health"
        )
        with pytest.raises(ValueError):
            dictate._local_health_url("not-a-url")
        script = Path("C:/work/voice-input-dictation/scripts/local_asr.sh")
        assert (
            dictate._windows_to_wsl_path(script)
            == "/mnt/c/work/voice-input-dictation/scripts/local_asr.sh"
        )

    def test_ensure_local_service_paths(self, monkeypatch: pytest.MonkeyPatch) -> None:
        run_script = Mock(return_value=True)
        ready = Mock(return_value=False)
        warmup = Mock(return_value=True)
        monkeypatch.setattr(dictate, "_run_local_service_script", run_script)
        monkeypatch.setattr(dictate, "_local_asr_ready", ready)
        monkeypatch.setattr(dictate, "_warmup_local_asr", warmup)

        assert dictate._ensure_local_service(make_cfg(backend="cloud")) is True
        run_script.assert_not_called()

        assert (
            dictate._ensure_local_service(make_cfg(backend="local"), wait=False) is True
        )
        assert run_script.call_count == 1
        ready.assert_called_once()
        warmup.assert_not_called()

        ready.return_value = True
        assert (
            dictate._ensure_local_service(make_cfg(backend="local"), wait=True) is True
        )
        warmup.assert_called_once()

    def test_ensure_local_service_launcher_failure_returns_false(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            dictate, "_run_local_service_script", Mock(return_value=False)
        )
        monkeypatch.setattr(dictate, "_local_asr_ready", Mock(return_value=False))
        assert (
            dictate._ensure_local_service(make_cfg(backend="local"), wait=True) is False
        )

    def test_ensure_local_service_async_only_for_local_autostart(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cloud_app = DictationApp(make_cfg(backend="cloud"), paste=False)
        local_app = DictationApp(
            make_cfg(backend="local", local_autostart=False), paste=False
        )
        auto_app = DictationApp(
            make_cfg(backend="local", local_autostart=True), paste=False
        )
        thread_cls = Mock()
        monkeypatch.setattr(dictate.threading, "Thread", thread_cls)
        cloud_app._ensure_local_service_async()
        thread_cls.assert_not_called()

        local_app._ensure_local_service_async()
        thread_cls.assert_not_called()

        auto_app._ensure_local_service_async()
        thread_cls.assert_called_once()
        kwargs = thread_cls.call_args.kwargs
        assert kwargs["target"] is dictate._ensure_local_service
        assert kwargs["args"] == (auto_app.cfg, True)
        assert kwargs["daemon"] is True
        _close_session(cloud_app)
        _close_session(local_app)
        _close_session(auto_app)

    def test_self_test_local_not_ready_returns_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dictate, "_ensure_local_service", lambda cfg, wait: False)
        assert dictate.self_test(make_cfg(backend="local")) == 1


class TestProcessBranchesOffline:
    def test_process_sets_overlay_backend_from_result(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = DictationApp(make_cfg(backend="local"), paste=False)

        def fake_asr(*args: Any, **kwargs: Any) -> str:
            sink = kwargs["backend_sink"]
            sink.append("cloud_fallback")
            return "文字"

        monkeypatch.setattr(dictate, "transcribe_wav", fake_asr)
        monkeypatch.setattr(dictate, "type_text", lambda s: True)
        audio = np.zeros(8000, dtype=np.int16).reshape(-1, 1)
        app._process(1, [audio], False)
        assert app.overlay.q.get_nowait() == ("preview", "文字", 1, "cloud_fallback")
        app._on_key_down()
        assert app.overlay.q.get_nowait() == ("recording", "", 1, "local")
        _close_session(app)

    def test_short_audio_hides_without_asr(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = DictationApp(make_cfg(), paste=True)
        posts: list[str] = []
        monkeypatch.setattr(
            app.overlay, "post", lambda a, t="", seq=-1: posts.append(a)
        )
        asr = Mock()
        monkeypatch.setattr(dictate, "transcribe_wav", asr)
        app._process(1, [], False)
        assert "hide" in posts and asr.call_count == 0
        _close_session(app)

    def test_normal_text_typed_and_previewed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = DictationApp(make_cfg(), paste=True)
        posts: list[tuple[str, str]] = []
        monkeypatch.setattr(
            app.overlay, "post", lambda a, t="", seq=-1: posts.append((a, t))
        )
        monkeypatch.setattr(dictate, "transcribe_wav", lambda *a, **k: "你好")
        typed: list[str] = []

        def fake_type(s: str) -> bool:
            typed.append(s)
            return True

        monkeypatch.setattr(dictate, "type_text", fake_type)
        audio = np.zeros(8000, dtype=np.int16).reshape(-1, 1)  # 0.5s
        app._process(2, [audio], False)
        assert typed == ["你好"]
        assert ("preview", "你好") in posts
        _close_session(app)

    def test_no_paste_flag_skips_typing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        app = DictationApp(make_cfg(), paste=False)
        monkeypatch.setattr(app.overlay, "post", lambda *a, **k: None)
        monkeypatch.setattr(dictate, "transcribe_wav", lambda *a, **k: "文字")
        typed: list[str] = []

        def fake_type(s: str) -> bool:
            typed.append(s)
            return True

        monkeypatch.setattr(dictate, "type_text", fake_type)
        app._process(1, [np.zeros(8000, dtype=np.int16).reshape(-1, 1)], False)
        assert typed == []
        _close_session(app)

    def test_asr_error_and_unexpected_error_contained(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class BoomError(Exception):
            pass

        app = DictationApp(make_cfg(), paste=True)
        posts: list[str] = []
        monkeypatch.setattr(
            app.overlay, "post", lambda a, t="", seq=-1: posts.append(a)
        )
        monkeypatch.setattr(
            dictate, "transcribe_wav", Mock(side_effect=requests.ConnectionError("net"))
        )
        app._process(1, [np.zeros(8000, dtype=np.int16).reshape(-1, 1)], False)
        monkeypatch.setattr(dictate, "transcribe_wav", Mock(side_effect=BoomError("x")))
        app._process(2, [np.zeros(8000, dtype=np.int16).reshape(-1, 1)], False)
        assert posts.count("error") == 2
        _close_session(app)


class TestKeyStateMachine:
    def test_debounce_and_manual_reset(self) -> None:
        app = DictationApp(make_cfg(), paste=False)
        app._on_key_down()
        app._on_key_down()
        assert app.is_recording is True and app.work_q.qsize() == 0
        app._finish_recording()
        assert app.is_recording is False and app.work_q.qsize() == 1
        app._finish_recording()  # second finish is a no-op
        assert app.work_q.qsize() == 1
        app._manual_reset()
        assert app.key_held is False and app.is_recording is False
        _close_session(app)


class TestTypeTextOffline:
    class _FakeUser32:
        def __init__(self, ret: int | None = None) -> None:
            self.ret = ret
            self.events: list[tuple[int, int, int]] = []
            self.sizes: list[int] = []

        def SendInput(self, n: int, ptr: Any, cb: int) -> int:
            self.sizes.append(cb)
            for i in range(n):
                ki = ptr[i]._input.ki
                self.events.append((ki.wScan, ki.dwFlags, ki.wVk))
            return n if self.ret is None else self.ret

    def test_emoji_surrogate_flags_and_cb_size(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = self._FakeUser32()
        monkeypatch.setattr(dictate, "_send_input_api", lambda: fake)
        assert type_text("a😀") is True
        assert fake.sizes == [ctypes.sizeof(dictate._INPUT)]
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            assert fake.sizes == [40]
        down = dictate.KEYEVENTF_UNICODE
        up = dictate.KEYEVENTF_UNICODE | dictate.KEYEVENTF_KEYUP
        assert fake.events == [
            (ord("a"), down, 0),
            (ord("a"), up, 0),
            (0xD83D, down, 0),
            (0xD83D, up, 0),
            (0xDE00, down, 0),
            (0xDE00, up, 0),
        ]

    def test_partial_or_zero_send_returns_false(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dictate, "_send_input_api", lambda: self._FakeUser32(0))
        assert type_text("ab") is False
        monkeypatch.setattr(dictate, "_send_input_api", lambda: self._FakeUser32(3))
        assert type_text("ab") is False

    def test_empty_text_skips_send_input(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = self._FakeUser32(0)
        monkeypatch.setattr(dictate, "_send_input_api", lambda: fake)
        assert type_text(" \n ") is True
        assert fake.sizes == []


class TestCancellationAndOverlayState:
    def _app_with_posts(
        self, monkeypatch: pytest.MonkeyPatch, paste: bool = True
    ) -> tuple[Any, list[tuple[str, str]]]:
        app = DictationApp(make_cfg(), paste=paste)
        posts: list[tuple[str, str]] = []
        monkeypatch.setattr(
            app.overlay, "post", lambda a, t="", seq=-1: posts.append((a, t))
        )
        return app, posts

    def test_reset_cancels_queued_old_seq_tasks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app, posts = self._app_with_posts(monkeypatch)
        audio = np.zeros(8000, dtype=np.int16).reshape(-1, 1)
        app._on_key_down()  # seq=1 recording
        app.work_q.put((1, [audio], False))
        app._manual_reset()
        assert app.reset_seq == 1
        assert app._is_cancelled_seq(1) is True
        assert posts[-1] == ("hide", "")

        asr = Mock()
        monkeypatch.setattr(dictate, "transcribe_wav", asr)
        app._process(1, [audio], False)
        asr.assert_not_called()
        _close_session(app)

    def test_reset_during_inflight_asr_blocks_typing_and_spares_new_recording(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app, posts = self._app_with_posts(monkeypatch)
        asr_started = threading.Event()
        asr_release = threading.Event()

        def slow_asr(*a: Any, **k: Any) -> str:
            asr_started.set()
            asr_release.wait(5.0)
            return "不应出现的旧文本"

        monkeypatch.setattr(dictate, "transcribe_wav", slow_asr)
        typed: list[str] = []
        monkeypatch.setattr(dictate, "type_text", lambda s: typed.append(s) or True)
        audio = np.zeros(8000, dtype=np.int16).reshape(-1, 1)
        app._on_key_down()  # seq=1 recording
        worker = threading.Thread(target=app._process, args=(1, [audio], False))
        worker.start()
        try:
            assert asr_started.wait(2.0)
            app._manual_reset()  # hook thread triggers reset while ASR blocked
            assert app.reset_seq == 1 and app.is_recording is False
            app._on_key_down()  # recording started after reset must survive
            assert app.seq == 2 and app.is_recording is True
        finally:
            asr_release.set()
            worker.join(2.0)
        assert typed == []
        assert all(a != "preview" for a, _ in posts)
        assert app._is_cancelled_seq(1) is True
        assert app._is_cancelled_seq(2) is False
        app._finish_recording(release_key=True)
        _close_session(app)

    def test_fast_successive_dictation_does_not_drop_older_text(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app, posts = self._app_with_posts(monkeypatch)
        monkeypatch.setattr(dictate, "transcribe_wav", lambda *a, **k: "第一句")
        typed: list[str] = []
        monkeypatch.setattr(dictate, "type_text", lambda s: typed.append(s) or True)
        app._on_key_down()  # seq=1 starts and finishes
        app._finish_recording()
        app._on_key_down()  # seq=2 starts before seq=1 ASR returns
        audio = np.zeros(8000, dtype=np.int16).reshape(-1, 1)
        app._process(1, [audio], False)
        assert typed == ["第一句"]
        assert ("preview", "第一句") in posts
        _close_session(app)

    def test_send_input_failure_shows_error_not_preview(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app, posts = self._app_with_posts(monkeypatch)
        monkeypatch.setattr(dictate, "transcribe_wav", lambda *a, **k: "有文字")
        monkeypatch.setattr(dictate, "type_text", lambda s: False)
        audio = np.zeros(8000, dtype=np.int16).reshape(-1, 1)
        app._process(1, [audio], False)
        actions = [a for a, _ in posts]
        assert "error" in actions and "preview" not in actions
        _close_session(app)

    def test_asr_cancelled_is_silent_in_process(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app, posts = self._app_with_posts(monkeypatch)

        def raise_cancel(*a: Any, **k: Any) -> str:
            raise dictate._ASRCancelled

        monkeypatch.setattr(dictate, "transcribe_wav", raise_cancel)
        audio = np.zeros(8000, dtype=np.int16).reshape(-1, 1)
        app._process(1, [audio], False)
        assert posts == []
        _close_session(app)

    def test_is_stale_overlay_action_matrix(self) -> None:
        actions = ("preview", "empty", "error", "hide", "recording", "busy")
        for action in actions:
            assert is_stale_overlay_action(action, 1, 2) is True
            assert is_stale_overlay_action(action, 2, 2) is False
            assert is_stale_overlay_action(action, 3, 2) is False
            assert is_stale_overlay_action(action, -1, 2) is False

    def test_auto_stop_keeps_key_held_until_release(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = DictationApp(make_cfg(max_seconds=1), paste=False)
        monkeypatch.setattr(app.overlay, "post", lambda *a, **k: None)
        app._on_key_down()  # seq=1
        indata = np.zeros((480, 1), dtype=np.int16)
        app.start_time = app.start_time - 2.0
        app._audio_callback(indata, 480, None, None)  # triggers auto-stop
        assert app.is_recording is False and app.key_held is True
        assert app.work_q.qsize() == 1

        app._on_key_down()  # simulated key auto-repeat must NOT start seq=2
        assert app.seq == 1 and app.is_recording is False

        app._finish_recording(release_key=True)  # physical release
        assert app.key_held is False and app.work_q.qsize() == 1
        _close_session(app)

    def test_check_auto_stop_keeps_key_held(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = DictationApp(make_cfg(max_seconds=1), paste=False)
        monkeypatch.setattr(app.overlay, "post", lambda *a, **k: None)
        app._on_key_down()  # seq=1
        app.start_time = app.start_time - 2.0
        app._check_auto_stop()
        assert app.is_recording is False and app.key_held is True
        assert app.work_q.qsize() == 1
        app._on_key_down()  # repeat must NOT restart recording
        assert app.seq == 1 and app.is_recording is False
        app._finish_recording(release_key=True)
        assert app.key_held is False and app.work_q.qsize() == 1
        _close_session(app)

    def test_stale_auto_stop_does_not_finish_newer_recording(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = DictationApp(make_cfg(max_seconds=1), paste=False)
        monkeypatch.setattr(app.overlay, "post", lambda *a, **k: None)
        app._on_key_down()  # seq=1
        app._finish_recording(release_key=True)  # user releases seq=1
        app._on_key_down()  # user starts seq=2
        app._finish_recording(release_key=False, expected_seq=1)  # stale timeout
        assert app.is_recording is True and app.seq == 2
        assert app.key_held is True and app.work_q.qsize() == 1
        app._manual_reset()
        _close_session(app)


class TestGlobalHotkeyHook:
    class _Ev:
        def __init__(self, scan_code: int, event_type: str) -> None:
            self.scan_code = scan_code
            self.event_type = event_type

    def _down(self, scan: int) -> Any:
        return self._Ev(scan, dictate.keyboard.KEY_DOWN)

    def _up(self, scan: int) -> Any:
        return self._Ev(scan, dictate.keyboard.KEY_UP)

    def _setup(
        self, monkeypatch: pytest.MonkeyPatch, pressed: set[int] | None = None
    ) -> tuple[Any, list[tuple[str, str]], set[int], Mock]:
        app = DictationApp(make_cfg(), paste=False)
        posts: list[tuple[str, str]] = []
        monkeypatch.setattr(
            app.overlay, "post", lambda a, t="", seq=-1: posts.append((a, t))
        )
        pressed_vks: set[int] = set(pressed or ())
        monkeypatch.setattr(dictate, "_key_down", lambda vk: vk in pressed_vks)
        _FakeTimer.instances.clear()
        monkeypatch.setattr(dictate.threading, "Timer", _FakeTimer)
        unhook = Mock()
        monkeypatch.setattr(dictate.keyboard, "unhook_all", unhook)
        return app, posts, pressed_vks, unhook

    def test_ctrl_alt_q_quits_immediately_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app, posts, pressed, unhook = self._setup(
            monkeypatch, {dictate._VK_LCONTROL, dictate._VK_LMENU}
        )
        q = dictate._QUIT_KEY_SCAN
        assert app._on_global_key_event(self._down(q)) is False
        assert app.stop_event.is_set()
        assert ("quit", "") in posts
        assert unhook.call_count == 1
        assert len(_FakeTimer.instances) == 1
        assert _FakeTimer.instances[0].interval == 3.0
        assert _FakeTimer.instances[0].started is True
        assert _FakeTimer.instances[0].daemon is True
        assert app._on_global_key_event(self._down(q)) is False  # auto-repeat
        assert len(_FakeTimer.instances) == 1 and unhook.call_count == 1
        assert app._on_global_key_event(self._up(q)) is False
        pressed.clear()
        assert app._on_global_key_event(self._down(q)) is True  # plain typing q
        _close_session(app)

    def test_right_ctrl_with_left_alt_triggers_quit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app, _posts, _pressed, _unhook = self._setup(
            monkeypatch, {dictate._VK_RCONTROL, dictate._VK_LMENU}
        )
        assert app._on_global_key_event(self._down(dictate._QUIT_KEY_SCAN)) is False
        assert app.stop_event.is_set()
        _close_session(app)

    def test_altgr_does_not_trigger_quit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        app, posts, _pressed, unhook = self._setup(
            monkeypatch, {dictate._VK_LCONTROL, dictate._VK_RMENU}
        )
        assert app._on_global_key_event(self._down(dictate._QUIT_KEY_SCAN)) is True
        assert not app.stop_event.is_set()
        assert posts == [] and unhook.call_count == 0 and not _FakeTimer.instances
        _close_session(app)

    def test_extra_keys_do_not_break_chord(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app, _posts, _pressed, _unhook = self._setup(
            monkeypatch, {0x20, dictate._VK_LCONTROL, dictate._VK_LMENU}
        )
        assert app._on_global_key_event(self._down(dictate._QUIT_KEY_SCAN)) is False
        assert app.stop_event.is_set()
        _close_session(app)

    def test_ctrl_alt_r_resets_immediately(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app, posts, pressed, _unhook = self._setup(
            monkeypatch, {dictate._VK_LCONTROL, dictate._VK_LMENU}
        )
        r = dictate._RESET_KEY_SCAN
        app._on_key_down()  # seq=1 recording
        assert app.is_recording is True and app.seq == 1
        assert app._on_global_key_event(self._down(r)) is False
        assert app.reset_seq == 1
        assert app.is_recording is False and app.key_held is False
        assert ("hide", "") in posts
        assert app._on_global_key_event(self._down(r)) is False  # auto-repeat
        assert [a for a, _ in posts].count("hide") == 1
        assert app._on_global_key_event(self._up(r)) is False
        app._on_key_down()  # recording started after reset must survive
        assert app.seq == 2
        assert app._is_cancelled_seq(1) is True
        assert app._is_cancelled_seq(2) is False
        pressed.clear()
        assert app._on_global_key_event(self._down(r)) is True  # plain typing r
        _close_session(app)

    def test_missed_keyup_self_heals(self, monkeypatch: pytest.MonkeyPatch) -> None:
        app, posts, pressed, _unhook = self._setup(
            monkeypatch, {dictate._VK_LCONTROL, dictate._VK_LMENU}
        )
        r = dictate._RESET_KEY_SCAN
        app._on_key_down()
        assert app._on_global_key_event(self._down(r)) is False
        assert [a for a, _ in posts].count("hide") == 1
        assert app._reset_key_down is True
        app._reset_key_down_at = time.monotonic() - 5.0  # simulate lost key-up
        assert app._on_global_key_event(self._down(r)) is False
        assert [a for a, _ in posts].count("hide") == 2
        pressed.clear()
        app._reconcile_hotkey_state()
        assert app._reset_key_down is False
        _close_session(app)

    def test_modified_hotkey_passes_through(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = DictationApp(make_cfg(), paste=False)
        monkeypatch.setattr(dictate, "_key_down", lambda vk: vk == dictate._VK_LMENU)
        assert app._on_hotkey_press_event() is True
        assert app._on_hotkey_release_event() is True
        assert app._hotkey_q.qsize() == 0
        assert app._hotkey_pressed is False

    def test_hotkey_auto_repeat_ignored_and_long_gap_recovers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app, _posts, _pressed, _unhook = self._setup(monkeypatch)
        app._on_hotkey_down()
        app._on_hotkey_down()
        assert app._hotkey_q.qsize() == 1
        assert app._hotkey_press_id == 1
        app._hotkey_last_down_at = time.monotonic() - 5.0
        app._on_hotkey_down()
        assert app._hotkey_q.qsize() == 3
        assert app._hotkey_press_id == 2
        app._on_hotkey_up()
        app._on_hotkey_up()
        assert app._hotkey_q.qsize() == 4
        assert app._hotkey_pressed is False
        _close_session(app)

    def test_hook_exception_never_swallows_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app, _posts, _pressed, _unhook = self._setup(
            monkeypatch, {dictate._VK_LCONTROL, dictate._VK_LMENU}
        )

        def boom() -> bool:
            raise RuntimeError("boom")

        monkeypatch.setattr(dictate, "_ctrl_alt_chord_down", boom)
        assert app._on_global_key_event(self._down(dictate._QUIT_KEY_SCAN)) is True
        assert not app.stop_event.is_set()
        _close_session(app)

    def test_quit_during_blocked_asr_takes_effect_immediately(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app, posts, _pressed, unhook = self._setup(
            monkeypatch, {dictate._VK_LCONTROL, dictate._VK_LMENU}
        )
        asr_started = threading.Event()
        asr_release = threading.Event()

        def slow_asr(*a: Any, **k: Any) -> str:
            asr_started.set()
            asr_release.wait(5.0)
            return "旧文本"

        monkeypatch.setattr(dictate, "transcribe_wav", slow_asr)
        typed: list[str] = []
        monkeypatch.setattr(dictate, "type_text", lambda s: typed.append(s) or True)
        audio = np.zeros(8000, dtype=np.int16).reshape(-1, 1)
        worker = threading.Thread(target=app._process, args=(1, [audio], False))
        worker.start()
        try:
            assert asr_started.wait(2.0)
            t0 = time.monotonic()
            assert app._on_global_key_event(self._down(dictate._QUIT_KEY_SCAN)) is False
            assert time.monotonic() - t0 < 0.5
            assert app.stop_event.is_set()
            assert ("quit", "") in posts
            assert unhook.call_count == 1
            assert _FakeTimer.instances and _FakeTimer.instances[0].started is True
        finally:
            asr_release.set()
            worker.join(2.0)
        assert typed == []
        _close_session(app)


class TestStartupHelpers:
    def test_session_is_lazy_and_cached(self) -> None:
        app = DictationApp(make_cfg(), paste=False)
        assert app.session is None
        session = app._get_session()
        assert session is not None
        assert app._get_session() is session
        session.close()

    def test_resolve_hotkey_scans_caches_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dictate, "_scans_resolved", False)
        monkeypatch.setattr(dictate, "_QUIT_KEY_SCAN", 0)
        monkeypatch.setattr(dictate, "_RESET_KEY_SCAN", 0)
        calls: list[str] = []

        def fake_scan(key: str) -> tuple[int, ...]:
            calls.append(key)
            return (77,) if key == "q" else (78,)

        monkeypatch.setattr(dictate.keyboard, "key_to_scan_codes", fake_scan)
        dictate._resolve_hotkey_scans()
        assert dictate._QUIT_KEY_SCAN == 77
        assert dictate._RESET_KEY_SCAN == 78
        dictate._resolve_hotkey_scans()
        assert calls == ["q", "r"]

    def test_resolve_hotkey_scans_rejects_empty_result(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(dictate.keyboard, "key_to_scan_codes", lambda key: ())
        with pytest.raises(ValueError, match="Empty scan code"):
            dictate._resolve_hotkey_scans()
        assert dictate._scans_resolved is False

    def test_preload_modules_sets_done_when_thread_creation_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            dictate.threading, "Thread", Mock(side_effect=RuntimeError("boom"))
        )
        dictate._preload_modules()
        assert dictate._preload_done.is_set()

    def test_start_preload_rolls_back_on_thread_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            dictate.threading, "Thread", Mock(side_effect=RuntimeError("boom"))
        )
        dictate._start_preload()
        assert dictate._preload_started is False


class TestAudioStreamLifecycle:
    def _install_fake_sd(
        self,
        monkeypatch: pytest.MonkeyPatch,
        fail_start: bool = False,
        devices: list[dict[str, Any]] | None = None,
    ) -> tuple[Any, list[Any], type[Exception]]:
        fake = types.ModuleType("sounddevice")
        created: list[Any] = []
        fake_devices = devices or []
        fake.refresh_calls = []  # type: ignore[attr-defined]
        fake.open_attempts = []  # type: ignore[attr-defined]
        fake.fail_open = False  # type: ignore[attr-defined]
        fake.fail_device_ids = set()  # type: ignore[attr-defined]

        class PortAudioError(Exception):
            pass

        class InputStream:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs
                self.device = kwargs.get("device")
                self.started = False
                self.stopped = False
                self.closed = False
                fake.open_attempts.append(self.device)  # type: ignore[attr-defined]
                if fake.fail_open or self.device in fake.fail_device_ids:  # type: ignore[attr-defined]
                    raise PortAudioError("open failed")
                created.append(self)

            def start(self) -> None:
                if fail_start:
                    raise PortAudioError("fail")
                self.started = True

            def stop(self) -> None:
                self.stopped = True

            def close(self) -> None:
                self.closed = True

        def query_devices(device: Any = None, kind: Any = None) -> Any:
            if device is None:
                return fake_devices
            return fake_devices[int(device)]

        fake.PortAudioError = PortAudioError  # type: ignore[attr-defined]
        fake.InputStream = InputStream  # type: ignore[attr-defined]
        fake.query_devices = query_devices  # type: ignore[attr-defined]
        fake.default = types.SimpleNamespace(device=[1, 4])  # type: ignore[attr-defined]
        fake._terminate = lambda: fake.refresh_calls.append("terminate")  # type: ignore[attr-defined]
        fake._initialize = lambda: fake.refresh_calls.append("initialize")  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sounddevice", fake)
        return fake, created, PortAudioError

    def test_open_stream_uses_blocksize_zero_and_closes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _fake, created, _err = self._install_fake_sd(monkeypatch)
        app = DictationApp(make_cfg(), paste=False)
        app._open_stream()
        assert len(created) == 1
        stream = created[0]
        kwargs = stream.kwargs
        assert kwargs["samplerate"] == 16000
        assert kwargs["channels"] == 1
        assert kwargs["dtype"] == "int16"
        assert kwargs["blocksize"] == 0
        assert kwargs["device"] is None
        assert kwargs["callback"] == app._audio_callback
        assert stream.started is True
        assert app.stream is stream
        app._close_stream()
        assert stream.stopped is True and stream.closed is True
        assert app.stream is None

    def test_open_stream_start_failure_closes_and_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _fake, created, err = self._install_fake_sd(monkeypatch, fail_start=True)
        app = DictationApp(make_cfg(), paste=False)
        with pytest.raises(err):
            app._open_stream()
        assert len(created) == 1 and created[0].closed is True
        assert app.stream is None

    def test_close_stream_none_skips_sounddevice_import(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "sounddevice", None)
        app = DictationApp(make_cfg(), paste=False)
        app._close_stream()
        assert app.stream is None

    def test_callback_updates_heartbeat_while_idle(self) -> None:
        app = DictationApp(make_cfg(), paste=False)
        app.last_callback_at = 0.0
        app._audio_callback(np.zeros((160, 1), dtype=np.int16), 160, None, None)
        assert app.last_callback_at > 0.0

    def test_stale_stream_reopens_on_key_down(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _fake, created, _err = self._install_fake_sd(monkeypatch)
        app = DictationApp(make_cfg(), paste=False)
        app._open_stream()
        app.last_callback_at = time.monotonic() - 5.0
        posts: list[tuple[str, str]] = []
        monkeypatch.setattr(
            app.overlay, "post", lambda a, t="", seq=-1: posts.append((a, t))
        )
        app._on_key_down()
        assert len(created) == 2
        assert created[0].stopped is True and created[0].closed is True
        assert app.stream is created[1] and created[1].started is True
        assert app.is_recording is True
        assert ("recording", "") in posts
        app._finish_recording()
        app._close_stream()
        _close_session(app)

    def test_inactive_stream_reopens(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _fake, created, _err = self._install_fake_sd(monkeypatch)
        app = DictationApp(make_cfg(), paste=False)
        app._open_stream()
        created[0].active = False  # type: ignore[attr-defined]
        assert app._ensure_stream_fresh("test") is True
        assert len(created) == 2
        assert app.stream is created[1]
        app._close_stream()

    def test_empty_audio_reopens_stale_stream_and_posts_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _fake, created, _err = self._install_fake_sd(monkeypatch)
        app = DictationApp(make_cfg(), paste=False)
        app._open_stream()
        app.last_callback_at = time.monotonic() - 5.0
        posts: list[tuple[str, str]] = []
        monkeypatch.setattr(
            app.overlay, "post", lambda a, t="", seq=-1: posts.append((a, t))
        )
        asr = Mock()
        monkeypatch.setattr(dictate, "transcribe_wav", asr)
        app._process(1, [], False)
        assert asr.call_count == 0
        assert any(a == "error" and "未采集到音频" in t for a, t in posts)
        assert len(created) == 2
        assert created[0].closed is True
        assert app.stream is created[1]
        app._close_stream()
        _close_session(app)

    def test_empty_audio_with_fresh_stream_hides(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _fake, created, _err = self._install_fake_sd(monkeypatch)
        app = DictationApp(make_cfg(), paste=False)
        app._open_stream()
        app.last_callback_at = time.monotonic()
        posts: list[tuple[str, str]] = []
        monkeypatch.setattr(
            app.overlay, "post", lambda a, t="", seq=-1: posts.append((a, t))
        )
        app._process(1, [], False)
        assert ("hide", "") in posts
        assert len(created) == 1
        app._close_stream()
        _close_session(app)

    def test_key_down_stream_failure_shows_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = DictationApp(make_cfg(), paste=False)
        app._stream_monitor_started = True
        monkeypatch.setattr(
            app, "_ensure_stream_fresh", lambda reason, force=False: False
        )
        posts: list[tuple[str, str]] = []
        monkeypatch.setattr(
            app.overlay, "post", lambda a, t="", seq=-1: posts.append((a, t))
        )
        app._on_key_down()
        assert app.key_held is True
        assert app.is_recording is False
        assert app.seq == 1
        assert [a for a, _ in posts][:2] == ["recording", "error"]
        app._finish_recording(release_key=True)
        assert app.key_held is False

    def test_key_down_shows_overlay_before_slow_reopen(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = DictationApp(make_cfg(), paste=False)
        app._stream_monitor_started = True
        reopen_started = threading.Event()
        release_reopen = threading.Event()
        posts: list[tuple[str, str]] = []
        monkeypatch.setattr(
            app.overlay, "post", lambda a, t="", seq=-1: posts.append((a, t))
        )

        def slow_ensure(reason: str, force: bool = False) -> bool:
            reopen_started.set()
            release_reopen.wait(2.0)
            return True

        monkeypatch.setattr(app, "_ensure_stream_fresh", slow_ensure)
        app._start_hotkey_worker()
        try:
            t0 = time.perf_counter()
            app._on_hotkey_down()
            assert time.perf_counter() - t0 < 0.1
            assert reopen_started.wait(1.0)
            assert ("recording", "") in posts
            assert app.is_recording is False
            release_reopen.set()
            deadline = time.monotonic() + 2.0
            while not app.is_recording and time.monotonic() < deadline:
                time.sleep(0.01)
            assert app.is_recording is True
            app._on_hotkey_up()
            deadline = time.monotonic() + 2.0
            while app.key_held and time.monotonic() < deadline:
                time.sleep(0.01)
            assert app.key_held is False
            assert app.is_recording is False
            assert app.work_q.qsize() == 1
        finally:
            release_reopen.set()
            app.stop_event.set()
        _close_session(app)

    def test_manual_reset_during_slow_reopen_cancels_recording(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = DictationApp(make_cfg(), paste=False)
        app._stream_monitor_started = True
        reopen_started = threading.Event()
        release_reopen = threading.Event()
        posts: list[tuple[str, str]] = []
        monkeypatch.setattr(
            app.overlay, "post", lambda a, t="", seq=-1: posts.append((a, t))
        )

        def slow_ensure(reason: str, force: bool = False) -> bool:
            reopen_started.set()
            release_reopen.wait(2.0)
            return True

        monkeypatch.setattr(app, "_ensure_stream_fresh", slow_ensure)
        app._start_hotkey_worker()
        try:
            app._on_hotkey_down()
            assert reopen_started.wait(1.0)
            app._manual_reset()
            release_reopen.set()
            time.sleep(0.05)
            app._on_hotkey_down()  # auto-repeat while still held must be ignored
            time.sleep(0.05)
            assert app.is_recording is False
            assert app.key_held is False
            assert app.seq == 1
            assert app.work_q.qsize() == 0
            assert ("hide", "") in posts
            app._on_hotkey_up()
        finally:
            release_reopen.set()
            app.stop_event.set()
        _close_session(app)

    def test_slow_reopen_does_not_consume_max_seconds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = DictationApp(make_cfg(max_seconds=1), paste=False)
        app._stream_monitor_started = True

        def slow_ensure(reason: str, force: bool = False) -> bool:
            time.sleep(1.2)
            return True

        monkeypatch.setattr(app, "_ensure_stream_fresh", slow_ensure)
        app._on_key_down()
        assert app.is_recording is True
        assert time.monotonic() - app.start_time < 0.2
        app._check_auto_stop()
        assert app.is_recording is True
        app._finish_recording()
        _close_session(app)

    def test_release_during_slow_reopen_skips_recording(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = DictationApp(make_cfg(), paste=False)
        app._stream_monitor_started = True
        reopen_started = threading.Event()
        release_reopen = threading.Event()
        posts: list[tuple[str, str]] = []
        monkeypatch.setattr(
            app.overlay, "post", lambda a, t="", seq=-1: posts.append((a, t))
        )

        def slow_ensure(reason: str, force: bool = False) -> bool:
            reopen_started.set()
            release_reopen.wait(2.0)
            return True

        monkeypatch.setattr(app, "_ensure_stream_fresh", slow_ensure)
        app._start_hotkey_worker()
        try:
            app._on_hotkey_down()
            assert reopen_started.wait(1.0)
            app._on_hotkey_up()
            release_reopen.set()
            time.sleep(0.1)
            assert app.is_recording is False
            assert app.key_held is False
            assert app.work_q.qsize() == 0
            assert ("busy", "") not in posts
            assert posts[-1] == ("hide", "")
        finally:
            release_reopen.set()
            app.stop_event.set()
        _close_session(app)

    def test_finish_after_reset_skips_busy_and_work(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = DictationApp(make_cfg(), paste=False)
        posts: list[tuple[str, str]] = []
        monkeypatch.setattr(
            app.overlay, "post", lambda a, t="", seq=-1: posts.append((a, t))
        )
        app._on_key_down()
        app._manual_reset()
        app._finish_recording(release_key=True)
        assert app.work_q.qsize() == 0
        assert "busy" not in [a for a, _ in posts]
        assert posts[-1] == ("hide", "")
        _close_session(app)

    def test_worker_handles_auto_repeat_as_single_recording(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = DictationApp(make_cfg(), paste=False)
        posts: list[tuple[str, str]] = []
        monkeypatch.setattr(
            app.overlay, "post", lambda a, t="", seq=-1: posts.append((a, t))
        )
        app._start_hotkey_worker()
        try:
            app._on_hotkey_down()
            for _ in range(5):
                app._on_hotkey_down()
            deadline = time.monotonic() + 2.0
            while not app.is_recording and time.monotonic() < deadline:
                time.sleep(0.01)
            assert app.is_recording is True and app.seq == 1
            app._on_hotkey_up()
            deadline = time.monotonic() + 2.0
            while app.key_held and time.monotonic() < deadline:
                time.sleep(0.01)
            assert app.work_q.qsize() == 1
            assert [a for a, _ in posts].count("recording") == 1
        finally:
            app.stop_event.set()
        _close_session(app)

    def test_reopen_refreshes_devices_and_falls_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        devices = [
            {"name": "Mic A", "max_input_channels": 1, "hostapi": 0},
            {"name": "Default Mic", "max_input_channels": 1, "hostapi": 0},
            {"name": "Mic B", "max_input_channels": 1, "hostapi": 0},
        ]
        fake, created, _err = self._install_fake_sd(monkeypatch, devices=devices)
        app = DictationApp(make_cfg(), paste=False)
        app._open_stream()
        app._last_input_device_name = "Mic B"
        fake.fail_device_ids.add(1)
        app.last_callback_at = time.monotonic() - 5.0
        assert app._ensure_stream_fresh("test") is True
        assert fake.refresh_calls == ["terminate", "initialize"]
        assert fake.open_attempts == [None, 1, 2]
        assert app.stream is created[-1]
        assert app.stream.kwargs["device"] == 2
        assert app._last_input_device_name == "Mic B"
        assert app._reopen_failures == 0
        app._close_stream()

    def test_reopen_failure_backs_off_and_force_retries(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake, created, _err = self._install_fake_sd(monkeypatch)
        app = DictationApp(make_cfg(), paste=False)
        app._open_stream()
        fake.fail_open = True
        app.last_callback_at = time.monotonic() - 5.0
        assert app._ensure_stream_fresh("test") is False
        assert app._reopen_failures == 1
        assert app._next_stream_retry_at > time.monotonic()
        attempts = len(fake.open_attempts)
        assert app._ensure_stream_fresh("monitor") is False
        assert len(fake.open_attempts) == attempts
        assert app._ensure_stream_fresh("key-down", force=True) is False
        assert len(fake.open_attempts) == attempts + 1
        assert app._reopen_failures == 2
        fake.fail_open = False
        assert app._ensure_stream_fresh("key-down", force=True) is True
        assert app._reopen_failures == 0
        assert app._next_stream_retry_at == 0.0
        assert app.stream is created[-1]
        app._close_stream()


class TestSingleInstance:
    def test_duplicate_mutex_closes_handle(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_k32 = Mock()
        fake_k32.CreateMutexW.return_value = 123
        fake_k32.CloseHandle.return_value = 1
        monkeypatch.setattr(
            dictate.ctypes,
            "WinDLL",
            lambda name, use_last_error=True: fake_k32,
        )
        monkeypatch.setattr(
            dictate.ctypes, "get_last_error", lambda: dictate.ERROR_ALREADY_EXISTS
        )
        monkeypatch.setattr(dictate, "_mutex_handle", 999)
        assert dictate.acquire_single_instance("Local\\TestMutex") is False
        fake_k32.CloseHandle.assert_called_once_with(123)
        assert dictate._mutex_handle is None

    def test_create_mutex_failure_returns_false(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_k32 = Mock()
        fake_k32.CreateMutexW.return_value = None
        monkeypatch.setattr(
            dictate.ctypes,
            "WinDLL",
            lambda name, use_last_error=True: fake_k32,
        )
        monkeypatch.setattr(dictate.ctypes, "get_last_error", lambda: 5)
        monkeypatch.setattr(dictate, "_mutex_handle", None)
        assert dictate.acquire_single_instance("Local\\TestMutex") is False
        assert dictate._mutex_handle is None
        fake_k32.CloseHandle.assert_not_called()

    def test_success_stores_handle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_k32 = Mock()
        fake_k32.CreateMutexW.return_value = 456
        monkeypatch.setattr(
            dictate.ctypes,
            "WinDLL",
            lambda name, use_last_error=True: fake_k32,
        )
        monkeypatch.setattr(dictate.ctypes, "get_last_error", lambda: 0)
        monkeypatch.setattr(dictate, "_mutex_handle", None)
        assert dictate.acquire_single_instance("Local\\TestMutex") is True
        assert dictate._mutex_handle == 456


class TestQuitLifecycle:
    def test_quit_unhooks_immediately_and_watchdog_stays_armed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _FakeTimer.instances.clear()
        app = DictationApp(make_cfg(), paste=False)
        posts: list[str] = []
        monkeypatch.setattr(
            app.overlay, "post", lambda a, t="", seq=-1: posts.append(a)
        )
        monkeypatch.setattr(app.overlay, "start", lambda: None)
        monkeypatch.setattr(app.overlay, "thread", Mock())
        monkeypatch.setattr(app, "_open_stream", lambda: None)
        monkeypatch.setattr(app, "_close_stream", lambda: None)
        monkeypatch.setattr(dictate.threading, "Timer", _FakeTimer)
        monkeypatch.setattr(dictate, "_resolve_hotkey_scans", Mock())
        unhook_mock = Mock()
        monkeypatch.setattr(dictate.keyboard, "unhook_all", unhook_mock)
        monkeypatch.setattr(dictate.keyboard, "on_press_key", Mock())
        monkeypatch.setattr(dictate.keyboard, "on_release_key", Mock())
        monkeypatch.setattr(dictate.keyboard, "hook", Mock())

        app._request_quit()
        app._request_quit()  # second press is a no-op
        assert app.stop_event.is_set()
        assert posts == ["quit"]
        assert unhook_mock.call_count == 1  # unhooked immediately on first press
        assert len(_FakeTimer.instances) == 1
        assert _FakeTimer.instances[0].interval == 3.0
        assert _FakeTimer.instances[0].started is True
        assert _FakeTimer.instances[0].daemon is True

        # run() sees stop_event already set and enters finally cleanup
        app.run()
        assert _FakeTimer.instances[0].cancelled is False  # stays armed until exit
        _close_session(app)

    def test_run_registers_hooks_in_order_and_cleans_up(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[str] = []
        app = DictationApp(make_cfg(), paste=False)
        monkeypatch.setattr(app.overlay, "post", lambda *a, **k: None)
        monkeypatch.setattr(app.overlay, "thread", Mock())
        monkeypatch.setattr(app, "_open_stream", lambda: calls.append("open"))
        monkeypatch.setattr(app, "_close_stream", lambda: calls.append("close"))
        monkeypatch.setattr(
            dictate, "_resolve_hotkey_scans", lambda: calls.append("scans")
        )
        monkeypatch.setattr(app.overlay, "start", lambda: calls.append("overlay"))
        monkeypatch.setattr(
            dictate.keyboard, "on_press_key", lambda *a, **k: calls.append("press")
        )
        monkeypatch.setattr(
            dictate.keyboard, "on_release_key", lambda *a, **k: calls.append("release")
        )

        def fake_hook(*a: Any, **k: Any) -> None:
            calls.append("hook")
            app.stop_event.set()

        monkeypatch.setattr(dictate.keyboard, "hook", fake_hook)
        monkeypatch.setattr(
            dictate.keyboard, "unhook_all", lambda: calls.append("unhook")
        )
        app.run()
        assert calls == [
            "open",
            "scans",
            "overlay",
            "press",
            "release",
            "hook",
            "unhook",
            "close",
        ]
        _close_session(app)

    def test_run_registers_nonblocking_hotkey_callbacks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = DictationApp(make_cfg(), paste=False)
        monkeypatch.setattr(dictate, "_key_down", lambda vk: False)
        monkeypatch.setattr(app.overlay, "post", lambda *a, **k: None)
        monkeypatch.setattr(app.overlay, "thread", Mock())
        monkeypatch.setattr(app.overlay, "start", lambda: None)
        monkeypatch.setattr(app, "_open_stream", lambda: None)
        monkeypatch.setattr(app, "_close_stream", lambda: None)
        monkeypatch.setattr(dictate, "_resolve_hotkey_scans", Mock())
        callbacks: dict[str, Any] = {}
        monkeypatch.setattr(
            dictate.keyboard,
            "on_press_key",
            lambda key, cb, suppress=False: callbacks.__setitem__("press", cb),
        )
        monkeypatch.setattr(
            dictate.keyboard,
            "on_release_key",
            lambda key, cb, suppress=False: callbacks.__setitem__("release", cb),
        )

        def fake_hook(*a: Any, **k: Any) -> None:
            app.stop_event.set()

        monkeypatch.setattr(dictate.keyboard, "hook", fake_hook)
        monkeypatch.setattr(dictate.keyboard, "unhook_all", lambda: None)
        app.run()
        callbacks["press"](None)
        callbacks["release"](None)
        items = list(app._hotkey_q.queue)
        assert [item[0] for item in items] == ["down", "up"]
        _close_session(app)

    def test_main_flushes_logs_and_hard_exits(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called: list[str] = []

        class FakeApp:
            def __init__(self, cfg: Any, paste: bool = True) -> None:
                called.append(f"init:{paste}")

            def run(self) -> None:
                called.append("run")

        def fake_exit(code: int) -> None:
            called.append(f"exit:{code}")
            raise _ExitSentinel(code)

        monkeypatch.setattr(dictate, "setup_logger", lambda: called.append("logger"))
        monkeypatch.setattr(dictate, "_start_preload", lambda: called.append("preload"))
        monkeypatch.setattr(dictate, "load_config", lambda: make_cfg())
        monkeypatch.setattr(
            dictate,
            "acquire_single_instance",
            lambda name: called.append("mutex") or True,
        )
        monkeypatch.setattr(dictate, "DictationApp", FakeApp)
        monkeypatch.setattr(
            dictate.logging, "shutdown", lambda: called.append("shutdown")
        )
        monkeypatch.setattr(dictate.os, "_exit", fake_exit)
        monkeypatch.setattr(dictate.sys, "argv", ["dictate.py"])
        orig_sys = dictate.sys.excepthook
        orig_thread = threading.excepthook
        try:
            with pytest.raises(_ExitSentinel) as ei:
                dictate.main()
        finally:
            dictate.sys.excepthook = orig_sys
            threading.excepthook = orig_thread
        assert ei.value.code == 0
        assert called == [
            "logger",
            "mutex",
            "preload",
            "init:True",
            "run",
            "shutdown",
            "exit:0",
        ]

    def test_main_hard_exits_even_if_logging_shutdown_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called: list[str] = []

        class FakeApp:
            def __init__(self, cfg: Any, paste: bool = True) -> None:
                called.append(f"init:{paste}")

            def run(self) -> None:
                called.append("run")

        def boom() -> None:
            called.append("shutdown")
            raise RuntimeError("shutdown failed")

        def fake_exit(code: int) -> None:
            called.append(f"exit:{code}")
            raise _ExitSentinel(code)

        monkeypatch.setattr(dictate, "setup_logger", lambda: called.append("logger"))
        monkeypatch.setattr(dictate, "_start_preload", lambda: called.append("preload"))
        monkeypatch.setattr(dictate, "load_config", lambda: make_cfg())
        monkeypatch.setattr(
            dictate,
            "acquire_single_instance",
            lambda name: called.append("mutex") or True,
        )
        monkeypatch.setattr(dictate, "DictationApp", FakeApp)
        monkeypatch.setattr(dictate.logging, "shutdown", boom)
        monkeypatch.setattr(dictate.os, "_exit", fake_exit)
        monkeypatch.setattr(dictate.sys, "argv", ["dictate.py"])
        orig_sys = dictate.sys.excepthook
        orig_thread = threading.excepthook
        try:
            with pytest.raises(_ExitSentinel) as ei:
                dictate.main()
        finally:
            dictate.sys.excepthook = orig_sys
            threading.excepthook = orig_thread
        assert ei.value.code == 0
        assert called == [
            "logger",
            "mutex",
            "preload",
            "init:True",
            "run",
            "shutdown",
            "exit:0",
        ]

    def test_main_existing_instance_exits_early(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[str] = []
        monkeypatch.setattr(dictate, "setup_logger", lambda: None)
        monkeypatch.setattr(dictate, "load_config", lambda: make_cfg())
        monkeypatch.setattr(dictate, "acquire_single_instance", lambda name: False)
        monkeypatch.setattr(dictate, "_start_preload", lambda: calls.append("preload"))
        monkeypatch.setattr(dictate, "DictationApp", Mock())
        monkeypatch.setattr(dictate.os, "_exit", lambda code: calls.append("exit"))
        monkeypatch.setattr(dictate.sys, "argv", ["dictate.py"])
        orig_sys = dictate.sys.excepthook
        orig_thread = threading.excepthook
        try:
            dictate.main()
        finally:
            dictate.sys.excepthook = orig_sys
            threading.excepthook = orig_thread
        assert calls == []

    def test_main_run_error_exits_with_code_1(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called: list[str] = []

        class FakeApp:
            def __init__(self, cfg: Any, paste: bool = True) -> None:
                called.append(f"init:{paste}")

            def run(self) -> None:
                called.append("run")
                raise RuntimeError("boom")

        def fake_exit(code: int) -> None:
            called.append(f"exit:{code}")
            raise _ExitSentinel(code)

        monkeypatch.setattr(dictate, "setup_logger", lambda: called.append("logger"))
        monkeypatch.setattr(dictate, "_start_preload", lambda: called.append("preload"))
        monkeypatch.setattr(dictate, "load_config", lambda: make_cfg())
        monkeypatch.setattr(
            dictate,
            "acquire_single_instance",
            lambda name: called.append("mutex") or True,
        )
        monkeypatch.setattr(dictate, "DictationApp", FakeApp)
        monkeypatch.setattr(
            dictate.logging, "shutdown", lambda: called.append("shutdown")
        )
        monkeypatch.setattr(dictate.os, "_exit", fake_exit)
        monkeypatch.setattr(dictate.sys, "argv", ["dictate.py"])
        orig_sys = dictate.sys.excepthook
        orig_thread = threading.excepthook
        try:
            with pytest.raises(_ExitSentinel) as ei:
                dictate.main()
        finally:
            dictate.sys.excepthook = orig_sys
            threading.excepthook = orig_thread
        assert ei.value.code == 1
        assert called == [
            "logger",
            "mutex",
            "preload",
            "init:True",
            "run",
            "shutdown",
            "exit:1",
        ]
