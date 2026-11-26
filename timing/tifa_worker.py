"""Isolated TIFA process: keep its generic lib/modules imports out of SOFA."""
import contextlib
import json
import os
import re
import sys
import time
from pathlib import Path


def number_dictionary(clips, model_dir, output_dir):
    """Inject integer/decade readings without rewriting transcripts or model files."""
    from timing.numeric_lyrics import english_integer, english_numbers, TENS
    from timing.text import canonical_apostrophes
    from g2pflow.converters.dictionary import load_pronunciation_dict
    texts = [canonical_apostrophes(Path(c["audio"]).with_suffix(".txt").read_text(encoding="utf-8"))
             for c in clips]
    english = [text for text in texts if english_numbers(text)]
    readings = {n: english_integer(n) for text in english for n in re.findall(r"\b[0-9]+\b", text)}
    # Digit+s is a whole G2P word: a dictionary entry for 90 cannot claim '90s.
    # Use the checkpoint's plural decade pronunciation, including its final /z/.
    for text in english:
        for match in re.finditer(r"(?<![\w'])'?([2-9]0)'?s'?(?![\w'])", text, re.IGNORECASE):
            readings[match[0].lower()] = TENS[int(match[1]) // 10][:-1] + "ies"
    if not readings:
        return None
    lexicon = load_pronunciation_dict(model_dir / "dictionaries/ds_cmudict-07b.txt")
    entries = []
    for number, reading in sorted(readings.items()):
        words = reading.split()
        phones = [p for word in words for p in lexicon[word][0]]
        entries.append(number + "\t" + " ".join(phones))
    path = output_dir / "english_numbers.txt"
    path.write_text("\n".join(entries) + "\n", encoding="utf-8")
    return path


SILENT_MARKS = ("ー", "゜")


def restore_silent_marks(source, texts):
    """Re-attach marks the Japanese frontend deletes as silent units.

    MeCab can split a prolonged-sound mark into its own token. The Japanese
    converter maps that token to an empty path and the framework drops silent
    words entirely, so the character vanishes from the model's word list: every
    later word then shifts against the lyric text and the line cannot be mapped
    back to characters. The mark carries no separate pronunciation, so it is
    appended to the preceding word, whose phonemes stay unchanged.
    """
    from timing.text import kept, canonical_apostrophes
    if not texts or any(not kept(char) for text in texts for char in text):
        return list(texts), set()
    wanted = [char for char in canonical_apostrophes(source) if kept(char)]
    merged = [[] for _ in texts]
    pointer = 0
    for index, text in enumerate(texts):
        for char in text:
            while pointer < len(wanted) and wanted[pointer].lower() != char.lower():
                if index and wanted[pointer] in SILENT_MARKS:
                    merged[index - 1].append(wanted[pointer])
                    pointer += 1
                else:
                    return list(texts), set()
            if pointer >= len(wanted):
                return list(texts), set()
            merged[index].append(char)
            pointer += 1
    while pointer < len(wanted) and wanted[pointer] in SILENT_MARKS:
        merged[-1].append(wanted[pointer])
        pointer += 1
    if pointer != len(wanted) or any(not chars for chars in merged):
        return list(texts), set()
    result = ["".join(chars) for chars in merged]
    return result, {index for index, (before, after) in enumerate(zip(texts, result)) if before != after}


def display_plan(text, choice, kana, overrides, fallback):
    from timing.text import tokenize
    from timing.singing import japanese_parts
    words = tokenize(text, fine=False)
    if len(words) != 1 or words[0].spoken != text:
        return fallback
    word = words[0]
    pronunciation = overrides.get(text) or word.source_pronunciation
    if len(word.reading) != len(pronunciation):
        return fallback
    pieces = japanese_parts(word, True)
    cursor, expected, plan = 0, [], []
    for surface, reading in pieces:
        actual = pronunciation[cursor:cursor+len(reading)]
        cursor += len(reading)
        try:
            groups = [g for w in kana._convert(actual) for g in w.readings[0].paths[0]]
        except KeyError:
            # A missing script in the local reading only prevents fine display splitting.
            return fallback
        scripts = [g.script for g in groups]
        expected.extend(scripts)
        if not scripts and plan:
            plan[-1]["text"] += surface
            plan[-1]["flags"].append("shared_vowel_indivisible")
        else:
            plan.append({"text":surface, "group_count":len(scripts), "flags":[]})
    if cursor != len(pronunciation) or expected != choice["scripts"] or any(not p["group_count"] for p in plan):
        return fallback
    return plan


def display_plans(texts, selected, model_dir, japanese_overrides=None, shared_marks=()):
    from g2pflow.converters.japanese import JapaneseKanaConverter
    kana = JapaneseKanaConverter(dict_path=str(model_dir / "dictionaries/japanese_dict_full.txt"))
    overrides = japanese_overrides or {}
    plans = []
    for index, (text, choice) in enumerate(zip(texts, selected)):
        fallback = [{"text":text, "group_count":len(choice["scripts"]), "flags":["reading_mapping_indivisible"]}]
        if any(ph.startswith("en/") for ph in choice["phonemes"]):
            plan = None
        elif any(ph.startswith('zh/') for ph in choice['phonemes']):
            plan = [{'text':text, 'group_count':len(choice['scripts']), 'flags':['chinese_character']}]
        else:
            plan = display_plan(text, choice, kana, overrides, fallback)
        if index in shared_marks and plan:
            plan[-1]["flags"].append("prolonged_mark_shared")
        plans.append(plan)
    return plans


def transcripts(clips):
    """Read the transcript beside each clip, exactly as the G2P received it."""
    return {clip["id"]: Path(clip["audio"]).with_suffix(".txt").read_text(encoding="utf-8")
            for clip in clips}


def chinese_custom_words(source, texts, overrides):
    """Map manual phrase readings to their exact native word occurrences."""
    from timing.chinese import chinese_units, phrase_readings
    from timing.text import kept
    units = chinese_units(source)
    phrases = phrase_readings(units, overrides)
    manual, cursor = set(), 0
    for index, unit in enumerate(units):
        length = len(kept(unit.spoken).casefold())
        if unit.spoken in overrides or index in phrases:
            manual.update(range(cursor, cursor+length))
        cursor += length
    result, cursor = set(), 0
    for index, text in enumerate(texts):
        length = len(kept(text).casefold())
        if any(position in manual for position in range(cursor, cursor+length)):
            result.add(index)
        cursor += length
    return result


def refine_voice_events(backend, detector, event_tokens, spec, batch, path, spans, texts, selected):
    """Apply upstream event insertion and project the second pass onto lyric phones."""
    import torch
    from inference.module import _insert_voice_events

    events = detector.detect(batch["ved_waveform"], batch["duration"])[0]
    report = {"detected": events, "aligned": [], "second_pass": False}
    # The backend trims span output to the selected path's non-padding length.
    tokens, owners, groups = (tensor[0, :len(spans)] for tensor in path)
    event_ids = tokens.new_tensor(list(event_tokens.values()))
    # An explicitly transcribed event already participates in the first pass.
    if not events or torch.isin(tokens, event_ids).any():
        return spans, report
    result = {
        "tokens": tokens, "words": owners, "groups": groups, "spans": spans,
        "spectrogram": spec.features[0, :int(spec.mask[0].sum().item())],
        "texts": texts,
        "phonemes": [phone for candidate in selected for phone in candidate["phonemes"]],
        "group_scripts": [script for candidate in selected for script in candidate["scripts"]],
    }
    if not _insert_voice_events(result, events, event_tokens, backend.timestep):
        return spans, report
    lyric_mask = ~torch.isin(result["tokens"], event_ids)
    if not torch.equal(result["tokens"][lyric_mask], tokens):
        raise RuntimeError("TIFA VED changed the lyric phone sequence")
    second = backend.align(spec, tokens=result["tokens"].unsqueeze(0),
                           groups=result["groups"].unsqueeze(0), unit="frame", skip_penalty=.5)
    lyric_spans = second.spans[0, lyric_mask]
    if ((spans[:, 1] > spans[:, 0]) & (lyric_spans[:, 1] <= lyric_spans[:, 0])).any():
        report["fallback"] = "collapsed_lyric_phone"
        return spans, report
    event_spans = (second.spans[0, ~lyric_mask].float() * backend.timestep).tolist()
    report["aligned"] = [
        (name, start, end)
        for name, (start, end) in zip(
            (name for name in result["phonemes"] if name in event_tokens), event_spans, strict=True)
        if end > start
    ]
    report["second_pass"] = True
    return lyric_spans, report


def main():
    model_dir, request_path = map(Path, sys.argv[1:3])
    root = Path(__file__).resolve().parent.parent
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    runtime = model_dir / manifest.get("runtime_directory", "runtime")
    sys.path[:0] = [str(model_dir / "deps"), str(runtime), str(root)]
    import torch
    from inference.api import load_inference_model, load_g2p_config
    from inference.data import AudioTextDataset
    from lib.path_traversal import materialize_paths
    from lib.config.schema import ConfigurationScope
    import yaml
    from timing.japanese_dictionary import dictionary_dir

    request = json.loads(request_path.read_text(encoding="utf-8"))
    direct_mode = all('llm_direct_parts' in clip for clip in request['clips'])
    if direct_mode:
        from timing.llm_direct import write_pfml
        for clip in request['clips']:
            write_pfml(clip['audio'],clip['llm_direct_parts'])
    languages = request.get("languages", ["ja", "en"])
    if not languages or any(language not in ("ja", "en", "zh") for language in languages):
        raise ValueError("TIFA worker supports explicit zh/ja/en language scopes only")
    result_path = request_path.with_name("raw.json")
    with contextlib.redirect_stdout(sys.stderr):
        backend, vocabulary, config = load_inference_model(model_dir / "model.pt", scope=ConfigurationScope.FA)
    backend = backend.cuda().eval()
    detector = None
    event_tokens = {}
    detector_name = manifest.get("voice_event_detector")
    if detector_name and os.environ.get("TIMING_TIFA_VED") != "0":
        from inference.api import load_voice_event_detector
        from inference.module import VoiceEventInferenceModule
        from lib.vocabulary import NUM_RESERVED_TOKENS
        with contextlib.redirect_stdout(sys.stderr):
            model, events, ved_config = load_voice_event_detector(model_dir / detector_name / "model.pt")
        detector = VoiceEventInferenceModule(model, events, ved_config.features).cuda().eval()
        event_tokens = {event: vocabulary.encode(event, None) for event in events}
        if any(token is None or token < NUM_RESERVED_TOKENS for token in event_tokens.values()):
            raise ValueError("TIFA 主模型音素表缺少 VED 事件标签")
        print(f"TIFA 已启用 {detector_name} 两遍对齐", flush=True)
    cfg = yaml.safe_load((model_dir / "config.yaml").read_text(encoding="utf-8"))["inference"]["g2p"]
    from timing.tifa_pronunciation import ensure_apostrophes_registered, APOSTROPHE_PREPROCESSOR_ID
    ensure_apostrophes_registered()
    cfg['preprocessors'].insert(0,{'id':APOSTROPHE_PREPROCESSOR_ID})
    converters = []
    for converter in cfg["converters"]:
        if converter['id'] == 'chinese-pinyin':
            if 'zh' not in languages:
                continue
            from timing.chinese_tifa import ensure_registered as ensure_chinese, CONVERTER_ID as CHINESE_ID
            ensure_chinese()
            converter = {'id':CHINESE_ID,'language':'zh','kwargs':{}}
        elif converter["id"] == "japanese-mecab":
            if "ja" not in languages:
                continue
            converter["kwargs"]["unidic_dir"] = str(dictionary_dir()) if not direct_mode else ''
        elif converter.get("language") != "en" or "en" not in languages:
            continue
        for key in ("dict_path", "model_path"):
            value = converter.get("kwargs", {}).get(key)
            if value and value.startswith("@"):
                converter["kwargs"][key] = str(model_dir / value[1:])
        converters.append(converter)
    numeric = number_dictionary(request["clips"], model_dir, request_path.parent) if "en" in languages and not direct_mode else None
    sources = transcripts(request["clips"])
    if numeric:
        converters.insert(0, {"id": "dictionary", "language": "en", "kwargs": {"dict_path": str(numeric)}})
    if 'ja' in languages:
        from timing.tifa_pronunciation import ensure_loanwords_registered, LOANWORD_CONVERTER_ID
        ensure_loanwords_registered()
        converters.insert(0,{'id':LOANWORD_CONVERTER_ID,'language':'ja',
                             'kwargs':{'dict_path':str(model_dir/'dictionaries/japanese_dict_full.txt')}})
        from timing.tifa_pronunciation import ensure_numbers_registered, NUMBER_CONVERTER_ID
        ensure_numbers_registered()
        converters.insert(0,{'id':NUMBER_CONVERTER_ID,'language':'ja',
                             'kwargs':{'dict_path':str(model_dir/'dictionaries/japanese_dict_full.txt')}})
    from timing.singing import pronunciation_overrides
    from timing.tifa_pronunciation import ensure_registered, prepare_configs
    overrides = {'ja':{},'en':{},'zh':{}} if direct_mode else pronunciation_overrides(request.get("pronunciations") or root / "dictionaries" / "pronunciations.json")
    for converter in converters:
        if converter['id'] == 'timing-mandarin':
            converter['kwargs']['overrides'] = overrides.get('zh', {})
    # A shared English digit dictionary must not claim numbers in zh clips.
    # Per-clip language scopes still exclude this converter for Japanese input.
    converters.sort(key=lambda entry: entry['id'] != 'timing-mandarin')
    override_configs = prepare_configs(overrides, languages, request_path.parent, model_dir)
    if override_configs:
        ensure_registered()
        for index, entry in enumerate(override_configs):
            converters.insert(index, entry)
    cfg["converters"] = converters
    if direct_mode:
        cfg = {'preprocessors':[],'converters':[]}
    custom = request_path.with_name("g2p.yaml")
    custom.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    dataset = AudioTextDataset(filemap={r["id"]: Path(r["audio"]) for r in request["clips"]},
                              g2p_config=load_g2p_config(custom), g2p_root=model_dir,
                              vocabulary=vocabulary, audio_sample_rate=backend.sample_rate,
                              language=languages, oov_handling="raise",
                              **({"ved_sample_rate": detector.spec_fn.sample_rate} if detector is not None else {}))
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    results = []
    clips_by_id = {clip['id']:clip for clip in request['clips']}
    with torch.inference_mode():
        for index in range(len(dataset)):
            current_clip = clips_by_id[dataset.items[index][1]]
            dataset.language = current_clip.get('languages', languages)
            item = dataset[index]
            if item.get("skip"):
                raise ValueError(item.get("error") or item.get("warning") or "TIFA omitted an input")
            texts, shared_marks = restore_silent_marks(sources[item["identifier"]], item["texts"])
            batch = dataset.collate([item])
            batch = {key: value.cuda() if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
            spec = backend.spectrogram(batch["waveform"], batch["duration"])
            scored = backend.score(spec, paths=batch["paths"], words=batch["words"],
                                   candidates=batch["candidates"], unit="levenshtein")
            tokens, owners, groups = materialize_paths(batch["paths"], batch["words"], batch["groups"], scored.choices)
            selected = [candidates[choice-1] if choice > 0 else None
                        for candidates, choice in zip(item["lexicon"], scored.choices[0].tolist())]
            if not selected or any(word is None or not word["phonemes"] for word in selected):
                raise ValueError("TIFA selected an empty word pronunciation")
            phones = [phone for word in selected for phone in word["phonemes"]]
            aligned = backend.align(spec, tokens=tokens, groups=groups, unit="frame", skip_penalty=.5)
            frame_spans = aligned.spans[0]
            if len(phones) != len(frame_spans):
                raise ValueError("TIFA phone count mismatch")
            voice_events = None
            if detector is not None:
                frame_spans, voice_events = refine_voice_events(
                    backend, detector, event_tokens, spec, batch, (tokens, owners, groups),
                    frame_spans, item["texts"], selected)
            spans = (frame_spans.float() * backend.timestep).tolist()
            active_languages = current_clip.get('languages', languages)
            japanese = overrides["ja"] if "ja" in active_languages else {}
            english = overrides["en"] if "en" in active_languages else {}
            chinese = overrides.get('zh', {}) if 'zh' in active_languages else {}
            chinese_manual = chinese_custom_words(sources[item['identifier']], item['texts'], chinese) if chinese else set()
            for word_index, (text, choice) in enumerate(zip(item["texts"], selected)):
                if text in japanese or text.lower() in english or word_index in chinese_manual:
                    choice["custom_pronunciation"] = True
            if direct_mode:
                from timing.llm_direct import spoken
                direct_parts = current_clip['llm_direct_parts']
                if texts != [spoken(part['text']) for part in direct_parts] or len(selected)!=len(direct_parts):
                    raise ValueError('LLM 自主分段与原生 PFML 输入不一致。')
                for choice,part in zip(selected,direct_parts):
                    choice['llm_direct_candidate']=True
                    choice['llm_direct_reading']=part['reading']
                plans = [[{'text':text,'group_count':len(choice['scripts']),'flags':['llm_direct_candidate']}]
                         for text,choice in zip(texts,selected)]
            else:
                plans = display_plans(texts, selected, model_dir, japanese, shared_marks)
            row = {"id": item["identifier"], "texts": texts, "selected": selected,
                   "spans": spans, "phones": phones, "owners": owners[0].tolist(),
                   "groups": groups[0].tolist(), "agreement": float(aligned.agreement[0]),
                   "candidates": item["lexicon"], "frame_ms": backend.timestep*1000,
                   "display_plans":plans,
                   "skipped": [i for i, (a,b) in enumerate(spans) if b <= a]}
            if voice_events is not None:
                row["voice_events"] = voice_events
            results.append(row)
            result_path.write_text(json.dumps({"results":results}, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f'TIFA {index+1}/{len(dataset)} {item["identifier"]}', flush=True)
    result_path.write_text(json.dumps({"results":results, "languages":languages, "seconds":time.monotonic()-started,
                           "voice_event_detector":detector_name if detector is not None else None,
                           "peak_torch_allocated_gib":torch.cuda.max_memory_allocated()/2**30,
                           "pronunciation_overrides":{"ja":overrides["ja"] if "ja" in languages else {},
                                                      "zh":overrides.get('zh', {}) if 'zh' in languages else {},
                                                      "en":overrides["en"] if "en" in languages else {}}},
                          ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
