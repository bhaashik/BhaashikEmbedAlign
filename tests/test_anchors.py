"""Tests for bilingual anchor mapping and mining."""

import numpy as np

from bilingual_embeddings.anchors import (
    VectorStore,
    build_anchor_mapping,
    mine_anchors,
    read_text_vectors,
    train_hashed_subword_vectors,
    write_text_vectors,
)
from bilingual_embeddings.lexicon import LexiconEntry


def _toy_stores():
    source = VectorStore(
        words=["घर", "किताब", "नदी"],
        vectors=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
            ],
            dtype=np.float32,
        ),
    )
    target = VectorStore(
        words=["house", "book", "river"],
        vectors=np.asarray(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
            ],
            dtype=np.float32,
        ),
    )
    return source, target


def test_text_vector_roundtrip(tmp_path):
    store, _ = _toy_stores()
    path = tmp_path / "vectors.txt"

    write_text_vectors(store, path)
    loaded = read_text_vectors(path)

    assert loaded.words == store.words
    np.testing.assert_allclose(loaded.vectors, store.vectors, atol=1e-6)


def test_build_mapping_and_mine_anchors():
    source, target = _toy_stores()
    lexicon = [
        LexiconEntry("घर", "house", 1.0, "hin", "eng", "seed"),
        LexiconEntry("किताब", "book", 1.0, "hi", "en", "seed"),
    ]

    mapping = build_anchor_mapping(source, target, lexicon, src_lang="hi", tgt_lang="eng")
    anchors = mine_anchors(source, target, mapping, top_k=1, min_score=0.99)

    assert mapping.src_lang == "hin"
    assert mapping.tgt_lang == "eng"
    assert mapping.seed_pairs == 2
    assert {(entry.src_word, entry.tgt_word) for entry in anchors} == {
        ("घर", "house"),
        ("किताब", "book"),
        ("नदी", "river"),
    }


def test_anchor_mapping_save_load_roundtrip(tmp_path):
    source, target = _toy_stores()
    lexicon = [
        LexiconEntry("घर", "house", 1.0, "hin", "eng", "seed"),
        LexiconEntry("किताब", "book", 1.0, "hin", "eng", "seed"),
    ]
    mapping = build_anchor_mapping(source, target, lexicon, src_lang="hin", tgt_lang="eng")
    path = tmp_path / "mapping.npz"

    mapping.save(path)
    loaded = mapping.load(path)

    np.testing.assert_allclose(loaded.map_vectors(source.vectors), mapping.map_vectors(source.vectors))
    assert loaded.seed_pairs == 2


def test_train_hashed_subword_vectors_is_deterministic(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("घर किताब घर\n", encoding="utf-8")

    first = train_hashed_subword_vectors(corpus, dim=4)
    second = train_hashed_subword_vectors(corpus, dim=4)

    assert first.words == ["किताब", "घर"]
    np.testing.assert_allclose(first.vectors, second.vectors)
