import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import time

from num2words import num2words

from runtime import MODEL, OUTPUT

DEFAULT_OUTPUT = OUTPUT / "inferencia-estadistica"
NORMALIZER_VERSION = 1
REFERENCE_TEXT = "Hola. Esta es una prueba de voz en castellano."


def audio_signature(text, seed, reference_hash=None):
    settings = {"text": text, "seed": seed, "reference": reference_hash,
                "model": "Ming-3.0-tts-0.5B", "normalizer": NORMALIZER_VERSION,
                "max_length": 80, "pipeline": 1}
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cached_audio(path, signature):
    import soundfile as sf

    try:
        report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if report["signature"] != signature or report["sha256"] != file_hash(path):
            return None
        info = sf.info(path)
        if info.frames != report["frames"] or info.samplerate != 44100 or info.channels != 1:
            return None
        return report
    except (OSError, ValueError, KeyError, RuntimeError):
        return None


def synthesize_audio(model, text, output, signature, seed, reference=None):
    import numpy as np
    import soundfile as sf
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    waveform = model.synthesize(
        task="MULTILINGUAL", language_id="Spanish", text=text,
        prompt_wav_path=str(reference) if reference else None,
        prompt_text=REFERENCE_TEXT if reference else None,
        use_spk_emb=bool(reference), use_zero_spk_emb=not reference, max_length=80,
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    audio = waveform.detach().cpu().float().numpy().reshape(-1)
    if not audio.size or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 0.001:
        raise RuntimeError(f"Empty, invalid or silent audio: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".wav.tmp")
    sf.write(temporary, audio, model.sample_rate, format="WAV", subtype="PCM_16")
    temporary.replace(output)
    report = {
        "signature": signature, "sha256": file_hash(output), "text": text,
        "seed": seed, "reference": str(reference) if reference else None,
        "gpu": torch.cuda.get_device_name(), "sample_rate": model.sample_rate,
        "frames": len(audio), "duration_seconds": len(audio) / model.sample_rate,
        "generation_seconds": elapsed,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "peak_amplitude": float(np.max(np.abs(audio))),
        "clipped_fraction": float(np.mean(np.abs(audio) >= 0.9999)),
    }
    write_json(output.with_suffix(".json"), report)
    return report


def vtt_timestamp(seconds):
    milliseconds = round(seconds * 1000)
    hours, remainder = divmod(milliseconds, 3600000)
    minutes, remainder = divmod(remainder, 60000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"


def assemble_lesson(directory, lesson, parts):
    import numpy as np
    import soundfile as sf

    signature = hashlib.sha256("".join(report["signature"] for _, report in parts).encode()).hexdigest()
    existing = cached_audio(directory / "audio.wav", signature)
    if existing is not None and (directory / "audio.vtt").is_file():
        return existing
    rate = 44100
    position = 0
    timings = []
    cues = ["WEBVTT", ""]
    temporary = directory / "audio.wav.tmp"
    with sf.SoundFile(temporary, mode="w", samplerate=rate, channels=1, format="WAV", subtype="PCM_16") as destination:
        for index, (path, report) in enumerate(parts):
            scene = lesson["scenes"][index]
            start = position / rate
            for block in sf.blocks(path, blocksize=65536, dtype="int16"):
                destination.write(block)
                position += len(block)
            end = position / rate
            timings.append({"title": scene["title"], "chapter": scene["chapter"],
                            "start": start, "end": end, "text": scene["spoken_text"],
                            "audio": str(path.relative_to(directory))})
            cues.extend([str(index + 1), f"{vtt_timestamp(start)} --> {vtt_timestamp(end)}", scene["spoken_text"], ""])
            if index < len(parts) - 1:
                silence = np.zeros(round(rate * 0.3), dtype=np.int16)
                destination.write(silence)
                position += len(silence)
    temporary.replace(directory / "audio.wav")
    (directory / "audio.vtt").write_text("\n".join(cues) + "\n", encoding="utf-8")
    report = {"id": lesson["id"], "title": lesson["title"], "unit": lesson["unit"],
              "source": lesson["source"], "signature": signature,
              "sha256": file_hash(directory / "audio.wav"), "sample_rate": rate,
              "frames": position, "duration_seconds": position / rate,
              "generation_seconds": sum(part["generation_seconds"] for _, part in parts),
              "scene_count": len(parts), "scenes": timings,
              "subtitles": "Scene boundaries measured from audio; no word-level alignment.",
              "quality": "Signal validated; pronunciation has not been audited by listening."}
    write_json(directory / "audio.json", report)
    return report


def generate_course(manifest, output, seed, lesson_ids=None, max_scenes=None):
    import numpy as np
    import torch
    from generate import MingTTS
    from loguru import logger

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if lesson_ids and not set(lesson_ids).issubset({lesson["id"] for lesson in manifest["lessons"]}):
        raise ValueError("Unknown lesson ID")
    logger.disable("modeling_bailingmm")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    progress = {"status": "loading", "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "total_lessons": manifest["lesson_count"], "total_scenes": manifest["scene_count"],
                "completed_lessons": 0, "completed_scenes": 0, "generated_scenes": 0,
                "reused_scenes": 0, "audio_seconds": 0, "generation_seconds": 0,
                "gpu": torch.cuda.get_device_name(), "output_directory": str(output)}

    def save_progress(status):
        progress["status"] = status
        progress["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        write_json(output / "progreso.json", progress)

    save_progress("loading")
    try:
        model = MingTTS(str(MODEL), text_normalization=False)
        reference = output / "voz-referencia.wav"
        reference_signature = audio_signature(REFERENCE_TEXT, seed)
        if cached_audio(reference, reference_signature) is None:
            synthesize_audio(model, REFERENCE_TEXT, reference, reference_signature, seed)
        reference_hash = file_hash(reference)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model.prepare_prompt(str(reference), True)
        save_progress("running")
        for lesson in manifest["lessons"]:
            if lesson_ids and lesson["id"] not in lesson_ids:
                continue
            directory = output / lesson["directory"]
            parts = []
            progress["current_lesson"] = lesson["title"]
            for index, scene in enumerate(lesson["scenes"], 1):
                path = directory / "fragmentos" / f"{index:03d}.wav"
                signature = audio_signature(scene["spoken_text"], seed, reference_hash)
                report = cached_audio(path, signature)
                if report is None:
                    report = synthesize_audio(model, scene["spoken_text"], path, signature, seed, reference)
                    progress["generated_scenes"] += 1
                else:
                    progress["reused_scenes"] += 1
                parts.append((path, report))
                progress["completed_scenes"] += 1
                progress["audio_seconds"] += report["duration_seconds"]
                progress["generation_seconds"] += report["generation_seconds"]
                progress["current_scene"] = {"number": index, "title": scene["title"], "total": len(lesson["scenes"])}
                save_progress("running")
                print(f"[{progress['completed_scenes']}/{progress['total_scenes']}] {lesson['id']} {index}/{len(lesson['scenes'])}: {report['duration_seconds']:.1f}s audio", flush=True)
                if max_scenes and progress["completed_scenes"] >= max_scenes and index < len(lesson["scenes"]):
                    save_progress("paused")
                    return progress
            report = assemble_lesson(directory, lesson, parts)
            lesson["audio"] = str((directory / "audio.wav").relative_to(output))
            lesson["duration_seconds"] = report["duration_seconds"]
            lesson["status"] = "complete"
            progress["completed_lessons"] += 1
            write_json(output / "curso.json", manifest)
            if max_scenes and progress["completed_scenes"] >= max_scenes:
                save_progress("paused")
                return progress
        manifest["status"] = "complete" if progress["completed_lessons"] == manifest["lesson_count"] else "partial"
        write_json(output / "curso.json", manifest)
        save_progress(manifest["status"])
        return progress
    except BaseException as error:
        progress["error"] = str(error)
        save_progress("paused" if isinstance(error, KeyboardInterrupt) else "failed")
        raise


def spoken_number(match):
    value = match.group()
    if "," not in value and re.fullmatch(r"[1-9]\d{0,2}(?:\.\d{3})+", value):
        value = value.replace(".", "")
    parts = re.split(r"[.,]", value, maxsplit=1)
    words = num2words(int(parts[0]), lang="es")
    if len(parts) == 2:
        words += " coma " + " ".join(num2words(int(digit), lang="es") for digit in parts[1])
    return words


def spoken_text(text):
    text = re.sub(r"\{([^{}]*)\}", lambda match: " conjunto de " + match[1].replace(",", ", ") + " fin del conjunto ", text)
    text = re.sub(r"\b\d+(?:,\d+){2,}\b", lambda match: match[0].replace(",", ", "), text)
    text = re.sub(r"(?<!\w)(\d+(?:[.,]\d+)?)[eE]([+-]?\d+)\b", r"\1 por diez elevado a \2", text)
    text = re.sub(r"(?<!\w)-(?=[A-Za-z\u03b1-\u03c9])", " menos ", text)
    text = re.sub(r"(?<=\d)(?=[A-Za-z\u03b1-\u03c9])|(?<=[A-Za-z\u03b1-\u03c9])(?=\d)", " por ", text)
    text = re.sub(r"\bF\u207b\u00b9", "funci\u00f3n inversa de distribuci\u00f3n", text)
    greek = {
        "\u03b1": "alfa", "\u03b2": "beta", "\u03b3": "gamma", "\u03b4": "delta",
        "\u03b5": "\u00e9psilon", "\u03b6": "zeta", "\u03b7": "eta", "\u03b8": "theta",
        "\u03ba": "kappa", "\u03bb": "lambda", "\u03bc": "mu", "\u03bd": "nu",
        "\u03be": "xi", "\u03c0": "pi", "\u03c1": "rho", "\u03c3": "sigma",
        "\u03c4": "tau", "\u03c6": "fi", "\u03c7": "ji", "\u03c8": "psi", "\u03c9": "omega",
    }
    for symbol, name in greek.items():
        text = text.replace(symbol, " " + name + " ").replace(symbol.upper(), " " + name + " may\u00fascula ")
    functions = {"P": "probabilidad de", "E": "esperanza de", "Var": "varianza de", "Cov": "covarianza de", "exp": "exponencial de", "log": "logaritmo de", "ln": "logaritmo natural de"}
    for function, name in functions.items():
        text = re.sub(r"\b" + function + r"\s*\(", name + " (", text)
    text = text.replace("<=", " menor o igual que ").replace(">=", " mayor o igual que ").replace("!=", " distinto de ")
    symbols = {
        "\u00d7": " por ", "\u2264": " menor o igual que ", "\u2265": " mayor o igual que ",
        "\u2212": " menos ", "\u207b": " elevado a menos ", "\u222a": " uni\u00f3n ",
        "\u2229": " intersecci\u00f3n ", "\u222b": " integral de ", "\u221a": " ra\u00edz de ",
        "\u00b9": " uno ", "\u00b2": " al cuadrado ", "\u00b3": " al cubo ",
        "%": " por ciento ", "=": " igual a ", "+": " m\u00e1s ", "/": " dividido entre ",
        "<": " menor que ", ">": " mayor que ", "^": " elevado a ", "|": " barra vertical ",
        "_": " sub\u00edndice ", "(": ", abre par\u00e9ntesis, ", ")": ", cierra par\u00e9ntesis, ",
        "[": ", abre corchete, ", "]": ", cierra corchete, ",
    }
    for symbol, words in symbols.items():
        text = text.replace(symbol, words)
    text = re.sub(r"(?<=\w)-(?=\d)|(?<=\d)\s*-\s*|(?<!\w)-(?=\d)", " menos ", text)
    text = re.sub(r"\d+(?:[.,]\d+)*", spoken_number, text)
    letters = {"B": "be", "C": "ce", "D": "de", "E": "e", "F": "efe", "G": "ge", "H": "hache", "I": "i", "J": "jota", "K": "ka", "L": "ele", "M": "eme", "N": "ene", "O": "o", "P": "pe", "Q": "cu", "R": "erre", "S": "ese", "T": "te", "U": "u", "V": "uve", "W": "uve doble", "X": "equis", "Y": "i griega", "Z": "zeta"}
    text = re.sub(r"\b[B-Z]\b", lambda match: letters[match[0]] + " may\u00fascula", text)
    text = re.sub(r"\b[b-df-hj-np-xz]\b", lambda match: letters[match[0].upper()], text)
    text = text.replace("jStat", "la biblioteca estad\u00edstica")
    return re.sub(r"\s+", " ", text).strip()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def prepare_course(source, output):
    source = source.resolve()
    output = output.resolve()
    export_directory = output / "fuente"
    export_directory.mkdir(parents=True, exist_ok=True)
    node_script = """
import {pathToFileURL} from 'node:url';
const root = process.argv[1];
const {COURSE} = await import(pathToFileURL(root + '/pages/inferencia/course.js'));
const {exportLectures} = await import(pathToFileURL(root + '/data-src/inferencia-estadistica/export-lecturas.mjs'));
exportLectures(process.argv[2]);
console.log(JSON.stringify({title:COURSE.title,units:COURSE.units.map(unit=>({id:unit.id,number:unit.number,title:unit.title,lessons:unit.lessons.map(lesson=>({id:lesson.id,title:lesson.title}))}))}));
"""
    try:
        result = subprocess.run(
            ["node", "--input-type=module", "--eval", node_script, str(source), str(export_directory)],
            check=True, capture_output=True, text=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Lecture export failed:\n{error.stderr}") from error
    course = json.loads(result.stdout)
    lectures = json.loads((export_directory / "lecturas.json").read_text(encoding="utf-8"))
    by_id = {lecture["id"]: lecture for lecture in lectures}
    planned = []
    for unit in course["units"]:
        unit_directory = f"{unit['number']:02d}-{unit['id']}"
        for position, lesson in enumerate(unit["lessons"], 1):
            lecture = by_id[lesson["id"]]
            directory = output / unit_directory / f"{position:02d}-{lesson['id']}"
            directory.mkdir(parents=True, exist_ok=True)
            transcript = "\n\n".join(scene["caption"] for scene in lecture["scenes"]) + "\n"
            (directory / "guion-original.txt").write_text(transcript, encoding="utf-8")
            for scene_index, scene in enumerate(lecture["scenes"]):
                caption = (lesson["title"] + ". " if scene_index == 0 else "") + scene["caption"]
                scene["spoken_text"] = spoken_text(caption)
            narration = "\n\n".join(scene["spoken_text"] for scene in lecture["scenes"]) + "\n"
            (directory / "guion.txt").write_text(narration, encoding="utf-8")
            planned.append({
                "id": lesson["id"], "title": lesson["title"],
                "unit": unit["title"], "unit_id": unit["id"],
                "directory": str(directory.relative_to(output)),
                "source": lecture["source"], "scenes": lecture["scenes"],
                "words": len(transcript.split()),
                "estimated_seconds": lecture["duration"],
            })
    if len(planned) != len(lectures) or len({lesson["id"] for lesson in planned}) != len(lectures):
        raise ValueError("The course and exported lectures do not match")
    manifest = {
        "title": course["title"], "source_directory": str(source),
        "model": "inclusionAI/Ming-3.0-tts-0.5B", "status": "prepared",
        "normalizer_version": NORMALIZER_VERSION,
        "lesson_count": len(planned), "scene_count": sum(len(lesson["scenes"]) for lesson in planned),
        "word_count": sum(lesson["words"] for lesson in planned),
        "estimated_audio_seconds": sum(lesson["estimated_seconds"] for lesson in planned),
        "lessons": planned,
    }
    write_json(output / "curso.json", manifest)
    return manifest


def load_course(source, output, refresh=False):
    snapshot = output / "curso.json"
    if refresh or not snapshot.is_file():
        return prepare_course(source, output)
    manifest = json.loads(snapshot.read_text(encoding="utf-8"))
    if manifest.get("normalizer_version") != NORMALIZER_VERSION:
        raise ValueError("The saved course uses another normalizer; prepare a new output directory")
    lessons = manifest["lessons"]
    if len(lessons) != manifest["lesson_count"] or sum(len(lesson["scenes"]) for lesson in lessons) != manifest["scene_count"]:
        raise ValueError("The saved course is incomplete")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Generate all statistics lessons with Ming on CUDA; resume completed fragments.")
    parser.add_argument("--source", type=Path, help="Course source project for new or refreshed exports")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--lesson", action="append", help="Generate only this lesson ID; repeat to select several.")
    parser.add_argument("--max-scenes", type=int, help="Stop after this many scenes, including reused scenes.")
    parser.add_argument("--seed", type=int, default=1895)
    args = parser.parse_args()
    if args.max_scenes is not None and args.max_scenes < 1:
        parser.error("--max-scenes must be positive")
    output = args.output.resolve()
    if args.status:
        print((output / "progreso.json").read_text(encoding="utf-8"))
        return
    if (args.prepare_only or not (output / "curso.json").is_file()) and not args.source:
        parser.error("Provide --source to export a course, or --output pointing to an existing curso.json directory")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".generation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another generation is already using this output directory")
        os.environ.setdefault("TQDM_DISABLE", "1")
        manifest = load_course(args.source, output, refresh=args.prepare_only)
        if args.prepare_only:
            result = {key: value for key, value in manifest.items() if key != "lessons"}
        else:
            result = generate_course(manifest, output, args.seed, args.lesson, args.max_scenes)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()