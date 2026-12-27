import pytest
from biembed.corpus_repair.mt_diagnostics import diagnose


def test_strata():
    class Tokenizer:
        all_special_tokens = ["mag_Deva"]
        unk_token_id = 0

        def __call__(self, text, truncation, add_special_tokens=True):
            return {"input_ids": [3, 0, 2] if add_special_tokens else [0]}

    row = dict(
        id="x",
        source="word 1",
        target="word 2",
        prediction="word 1",
        source_lang="mag_Deva",
        target_lang="hin_Deva",
        parallel=dict(flags=["numbers"], direction=dict(label="mixed")),
    )
    tok = Tokenizer()
    result = diagnose([row], tok, 2)
    a = result["mag_Deva-hin_Deva/direction-mixed"]
    assert (
        a["copied"] == a["reference_number_change"] == a["over_limit"] == a["unknown_pieces"] == 1
    )
    assert not a["number_change"]
    with pytest.raises(ValueError):
        diagnose([row, row])
    with pytest.raises(ValueError):
        diagnose([dict(row, source_lang="other")], tok)
