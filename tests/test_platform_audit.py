import json
import hashlib
import pytest
from biembed.corpus_repair.platform_audit import compare


def test_matched(tmp_path):
    def save(path, data):
        raw = json.dumps(data).encode()
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    folders = []
    for i in range(2):
        folder = tmp_path / str(i)
        folders.append(folder)
        routes = {}
        for src in ("mai_Deva", "bho_Deva", "mag_Deva"):
            (folder / src).mkdir(parents=True)
            path = folder / src / "indictrans2.jsonl"
            digest = save(
                path,
                dict(
                    id=src,
                    source="a",
                    target="b",
                    prediction=str(i),
                    source_lang=src,
                    target_lang="hin_Deva",
                ),
            )
            entry = dict(
                status="native" if src == "mai_Deva" else "proxy",
                processor_source="mai_Deva",
                scores={},
                sha256=digest,
            )
            routes[src] = dict(
                input_sha256="x", rows=1, systems=dict(indictrans2=entry)
            )
        report = dict(
            format="bhaashik.baselines/1",
            split="dev",
            cohort="x",
            pending=True,
            beams=4,
            batch_size=1,
            max_tokens=128,
            checkpoints=dict(indictrans2={"weights": "abc"}),
            routes=routes,
        )

        def record():
            digest = save(folder / "report.json", report)
            save(
                folder / "runtime.json",
                dict(format="bhaashik.gpu-run/1", report_sha256=digest),
            )

        record()
    assert (
        compare(folders, "indictrans2")[1]["routes"]["mai_Deva"]["changed_from_first"]
        == 1
    )
    for key, value in (
        ("beams", 1),
        ("cohort", "other"),
        ("checkpoints", {"indictrans2": {}}),
    ):
        old = report[key]
        report[key] = value
        record()
        with pytest.raises(ValueError, match="Incompatible"):
            compare(folders, "indictrans2")
        report[key] = old
    record()
    path.write_text("bad")
    with pytest.raises(ValueError, match="Checksum"):
        compare(folders, "indictrans2")
