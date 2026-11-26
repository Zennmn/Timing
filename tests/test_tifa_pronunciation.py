import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from timing import singing
from timing import tifa_pronunciation as tp

MODELS = Path(__file__).resolve().parent.parent / "models" / "tifa"


@pytest.mark.parametrize("collapse", [False, True])
def test_ved_refines_only_original_lyric_spans(monkeypatch, collapse):
    import torch
    from timing.tifa_worker import refine_voice_events

    detected = [("AP", .02, .04)]
    detector = SimpleNamespace(detect=lambda wave, duration: [detected])
    batch = {"ved_waveform": torch.zeros((1, 16)), "duration": torch.tensor([.16])}
    spec = SimpleNamespace(features=torch.zeros((1, 16, 1)), mask=torch.ones((1, 16), dtype=torch.bool))
    tokens = torch.tensor([[8, 9, 0]])
    groups = torch.tensor([[1, 2, 0]])
    base = torch.tensor([[0, 3], [5, 8]])

    def insert(result, events, event_tokens, timestep):
        assert events == detected
        assert result["phonemes"] == ["en/eh", "en/m"]
        assert result["group_scripts"] == ["e", "m"]
        assert result["tokens"].tolist() == [8, 9]
        assert result["words"].tolist() == [1, 1]
        result.update(tokens=torch.tensor([8, event_tokens["AP"], 9]),
                      groups=torch.tensor([1, 2, 3]), phonemes=["en/eh", "AP", "en/m"])
        return True

    def align(spectrogram, *, tokens, groups, unit, skip_penalty):
        assert tokens.tolist() == [[8, 7, 9]]
        assert groups.tolist() == [[1, 2, 3]]
        assert unit == "frame"
        last_end = 4 if collapse else 9
        return SimpleNamespace(spans=torch.tensor([[[0, 2], [2, 4], [4, last_end]]]))

    module = ModuleType("inference.module")
    module._insert_voice_events = insert
    monkeypatch.setitem(sys.modules, "inference.module", module)
    spans, report = refine_voice_events(
        SimpleNamespace(timestep=.01, align=align), detector, {"AP": 7}, spec, batch,
        (tokens, torch.tensor([[1, 1, 0]]), groups), base, ["em"],
        [{"phonemes": ["en/eh", "en/m"], "scripts": ["e", "m"]}],
    )
    assert report["detected"] == detected
    if collapse:
        assert torch.equal(spans, base)
        assert report["fallback"] == "collapsed_lyric_phone"
        assert not report["second_pass"]
        assert not report["aligned"]
    else:
        assert spans.tolist() == [[0, 2], [4, 9]]
        assert report["second_pass"]
        name, start, end = report["aligned"][0]
        assert name == "AP"
        assert (start, end) == pytest.approx((.02, .04))


@pytest.fixture(scope="module")
def g2pflow():
    if not (MODELS / "deps/g2pflow").is_dir() or not (MODELS / "dictionaries/japanese_dict_full.txt").is_file():
        pytest.skip("TIFA 依赖或词典未下载")
    sys.path.insert(0, str(MODELS / "deps"))
    import g2pflow
    return g2pflow


def test_override_loader_validates_japanese_kana_and_english_phones(tmp_path):
    path = tmp_path / "pronunciations.json"
    path.write_text(json.dumps({"ja": {"今日": "キョー"}, "en": {"Word": ["z", "iy"]}}, ensure_ascii=False), encoding="utf-8")
    assert singing.pronunciation_overrides(path) == {"ja": {"今日": "キョー"}, "en": {"word": ["z", "iy"]}, "zh": {}}
    path.write_text(json.dumps({"ja": {"今日": "kyou"}, "en": {}}, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="假名"):
        singing.pronunciation_overrides(path)
    path.write_text(json.dumps({"ja": {}, "en": {"word": ["z", 3]}}, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="音素数组"):
        singing.pronunciation_overrides(path)
    assert singing.pronunciation_overrides(tmp_path / "missing.json") == {"ja": {}, "en": {}, "zh": {}}


def test_prepare_configs_writes_only_active_languages(tmp_path):
    overrides = {"ja": {"今日": "キョー"}, "en": {"hello": ["hh", "ah"]}}
    japanese = tp.prepare_configs(overrides, ["ja"], tmp_path, MODELS)
    assert [entry["id"] for entry in japanese] == [tp.CONVERTER_ID]
    assert japanese[0]["language"] == "ja"
    assert json.loads(Path(japanese[0]["kwargs"]["overrides_path"]).read_text(encoding="utf-8")) == {"ja": {"今日": "キョー"}}
    assert not (tmp_path / "english_overrides.txt").exists()

    folder = tmp_path / "second"
    folder.mkdir()
    english = tp.prepare_configs(overrides, ["en"], folder, MODELS)
    assert english == [{"id": "dictionary", "language": "en", "kwargs": {"dict_path": str(folder / "english_overrides.txt")}}]
    assert (folder / "english_overrides.txt").read_text(encoding="utf-8") == "hello\thh ah\n"

    assert tp.prepare_configs({"ja": {}, "en": {}}, ["ja", "en"], tmp_path, MODELS) == []


def test_prepare_configs_rejects_english_phone_with_whitespace(tmp_path):
    with pytest.raises(ValueError, match="空白"):
        tp.prepare_configs({"ja": {}, "en": {"word": ["z z"]}}, ["en"], tmp_path, MODELS)


def test_worker_request_records_pronunciations_path(tmp_path, monkeypatch):
    from timing import tifa

    class Proc:
        stdout = []

        def __init__(self, *args, **kwargs):
            pass

        def wait(self):
            return 1

    monkeypatch.setattr(tifa.subprocess, "Popen", Proc)
    folder = tmp_path / "tifa"
    folder.mkdir()
    with pytest.raises(RuntimeError):
        tifa.run_worker(folder, [], lambda _: None, pronunciations=tmp_path / "pron.json")
    payload = json.loads((folder / "request.json").read_text(encoding="utf-8"))
    assert payload == {"clips": [], "pronunciations": str(tmp_path / "pron.json")}

    second = tmp_path / "second"
    second.mkdir()
    with pytest.raises(RuntimeError):
        tifa.run_worker(second, [], lambda _: None)
    assert "pronunciations" not in json.loads((second / "request.json").read_text(encoding="utf-8"))


def test_japanese_override_converter_forces_reading(g2pflow, tmp_path):
    tp.ensure_registered()
    from g2pflow import get_converter
    table = tmp_path / "japanese_overrides.json"
    table.write_text(json.dumps({"ja": {"今日": "キョー"}}, ensure_ascii=False), encoding="utf-8")
    converter = get_converter(tp.CONVERTER_ID)(
        overrides_path=str(table), dict_path=str(MODELS / "dictionaries/japanese_dict_full.txt"))
    word = converter.convert("今日")[0]
    assert word.text == "今日"
    path = word.readings[0].paths[0]
    assert [group.script for group in path] == ["kyo"]
    assert [phone for group in path for phone in group.phonemes] == ["ky", "o"]
    assert converter.find("あの今日も") == (2, 4)
    assert converter.find("あの昨日も") is None


def test_display_plan_uses_override_reading(g2pflow):
    from timing import tifa_worker
    choice = {"phonemes": ["ja/n", "ja/u", "ja/m", "ja/u"], "scripts": ["nu", "mu"]}
    plan = tifa_worker.display_plans(["飲む"], [choice], MODELS, {"飲む": "ヌム"})
    assert plan == [[{"text": "飲", "group_count": 1, "flags": []},
                     {"text": "む", "group_count": 1, "flags": []}]]
    fallback = tifa_worker.display_plans(["飲む"], [choice], MODELS, None)
    unavailable = tifa_worker.display_plans(["飲む"], [choice], MODELS, {"飲む": "*ム"})
    assert unavailable == fallback
    assert fallback == [[{"text": "飲む", "group_count": 2, "flags": ["reading_mapping_indivisible"]}]]


def test_map_result_marks_custom_pronunciation():
    from timing.schema import Line
    from timing.tifa import map_result
    row = {"texts": ["hi"], "selected": [{"phonemes": ["en/h", "en/ay"], "custom_pronunciation": True}],
           "display_plans": [None], "owners": [1, 1], "groups": [1, 1], "phones": ["en/h", "en/ay"],
           "spans": [[.1, .2], [.2, .5]], "skipped": []}
    line = Line("hi")
    map_result(line, row, 0)
    assert any("custom_pronunciation" in unit.flags for unit in line.words)
