"""Compare matched private dev predictions across GPU runtimes."""

import argparse
import hashlib
import json
from pathlib import Path
from .mt_diagnostics import diagnose


def checked(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Checksum mismatch for " + path.name)
    return raw


def compare(folders, system):
    reference = None
    result = []
    for folder in folders:
        env = json.loads((folder / "runtime.json").read_bytes())
        report = json.loads(checked(folder / "report.json", env["report_sha256"]))
        if (env["format"], report["format"], report["split"]) != (
            "bhaashik.gpu-run/1",
            "bhaashik.baselines/1",
            "dev",
        ):
            raise ValueError("Expected Phase 5.5 development results")
        settings = [
            report[k]
            for k in ("cohort", "pending", "beams", "batch_size", "max_tokens")
        ]
        if system != "copy":
            settings.append(report["checkpoints"][system])
        results = {}
        predictions = {}
        for src in ("bho_Deva", "mai_Deva", "mag_Deva"):
            route = report["routes"][src]
            entry = route["systems"][system]
            settings.append(
                (
                    route["input_sha256"],
                    route["rows"],
                    entry["status"],
                    entry.get("processor_source"),
                )
            )
            if entry["status"] == "unsupported-native":
                results[src] = dict(status=entry["status"])
                continue
            raw = checked(folder / src / (system + ".jsonl"), entry["sha256"])
            rows = [json.loads(line) for line in raw.splitlines()]
            if len(rows) != route["rows"] or any(
                (r["source_lang"], r["target_lang"]) != (src, "hin_Deva") for r in rows
            ):
                raise ValueError("Wrong prediction direction or count")
            settings.append(
                [
                    (r["id"], r.get("document_id"), r["source"], r["target"])
                    for r in rows
                ]
            )
            predictions[src] = [r["prediction"] for r in rows]
            results[src] = dict(
                status=entry["status"],
                processor_source=entry["processor_source"],
                scores=entry["scores"],
                diagnostics=diagnose(rows),
            )
        if reference is None:
            reference = settings, predictions
        if reference[0] != settings:
            raise ValueError("Incompatible experiments")
        for src, values in predictions.items():
            results[src]["changed_from_first"] = sum(
                a != b for a, b in zip(values, reference[1][src])
            )
        result.append(dict(runtime=env, routes=results))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=["copy", "nllb", "indictrans2"])
    parser.add_argument("folders", nargs="+", type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
