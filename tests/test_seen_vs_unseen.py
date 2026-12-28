"""analysis/seen_vs_unseen.py --row-range: the groups come from a chosen range of cache rows.
A tiny random model and made-up text only: every number here is toy and says nothing about real models."""
import json
import sys

import numpy as np
import pytest
import torch

from qkn.cache import ActCache
from test_pin_jump import train_main
from test_smoke import SEQ, on_disk, setup  # noqa: F401 (fixtures)


def test_row_range_takes_the_groups_from_those_rows_only_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    from analysis import seen_vs_unseen
    root = on_disk[0]
    _, run = train_main(on_disk, tmp_path, monkeypatch, [], tokens=8 * SEQ)
    cache = ActCache(root / "cache")
    assert cache.n_seq == 24 and cache.heldout.shape[0] == 4
    given, real = [], seen_vs_unseen.evaluate

    def recording(model, layer, qn, kn, ids, **kw):
        given.append(ids.clone())
        return real(model, layer, qn, kn, ids, **kw)

    monkeypatch.setattr(seen_vs_unseen, "evaluate", recording)

    def go(*extra):
        given.clear()
        out = tmp_path / "svu.json"
        monkeypatch.setattr(sys, "argv", ["seen_vs_unseen.py", str(run), "--cache", str(root / "cache"), "--groups", "2",
                                          "--device", "cpu", "--out", str(out), *extra])
        seen_vs_unseen.main()
        return json.loads(out.read_text()), [g.numpy() for g in given]

    # without the option nothing changes: groups spread over the whole cache, saved under "seen"
    whole, ids = go()
    assert len(whole["seen"]) == 2 and "groups" not in whole and "row_range" not in whole
    rows = np.linspace(0, 23, 8).astype(int)
    assert np.array_equal(ids[0], cache.heldout.numpy())
    assert np.array_equal(ids[1], cache.ids[rows[0::2]]) and np.array_equal(ids[2], cache.ids[rows[1::2]])

    # with it, only rows 12 to 23 are read, and the result says which rows it used
    late, ids = go("--row-range", "12", "24")
    assert late["row_range"] == [12, 24] and late["cache"] == "cache"
    assert len(late["groups"]) == 2 and "seen" not in late
    assert late["unseen"] == whole["unseen"]  # the held-out documents do not depend on the range
    rows = np.linspace(12, 23, 8).astype(int)
    assert rows.min() == 12 and rows.max() == 23 and len(set(rows)) == 8
    assert np.array_equal(ids[1], cache.ids[rows[0::2]]) and np.array_equal(ids[2], cache.ids[rows[1::2]])
    for g in late["groups"]:
        assert all(np.isfinite(g[k]) for k in seen_vs_unseen.KEYS)

    # --each-heldout adds one result per held-out document; their token-weighted mean is the held-out number
    each, ids = go("--each-heldout")
    assert len(each["unseen_each"]) == 4 and each["unseen"] == whole["unseen"] and each["seen"] == whole["seen"]
    assert [i.shape[0] for i in ids[:5]] == [4, 1, 1, 1, 1]
    for k in ("kl_attn_pattern", "kl_next_token"):  # every document has the same number of scored positions
        assert np.mean([d[k] for d in each["unseen_each"]]) == pytest.approx(each["unseen"][k], rel=1e-4)

    # a range too small for the groups, or outside the cache, is refused instead of silently repeating rows
    for bad in (["20", "24"], ["12", "30"], ["16", "8"]):
        with pytest.raises(SystemExit):
            go("--row-range", *bad)
    assert torch.equal(cache.heldout, ActCache(root / "cache").heldout)


def test_doc_chunks_marks_every_sequence_and_the_chunks_option_uses_it_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    """The toy text is 30 documents of three sequences and a bit; the first 4 are held out and the cache holds the
    next 8, so the cached sequences are chunks 0, 1, 2 of eight documents."""
    from analysis import doc_chunks, seen_vs_unseen
    root = on_disk[0]
    _, run = train_main(on_disk, tmp_path, monkeypatch, [], tokens=8 * SEQ)
    cache = ActCache(root / "cache")
    marks = root / "cache" / doc_chunks.NAME
    given, real = [], seen_vs_unseen.evaluate

    def recording(model, layer, qn, kn, ids, **kw):
        given.append(ids.numpy().copy())
        return real(model, layer, qn, kn, ids, **kw)

    monkeypatch.setattr(seen_vs_unseen, "evaluate", recording)

    def go(*extra):
        given.clear()
        out = tmp_path / "svu.json"
        monkeypatch.setattr(sys, "argv", ["seen_vs_unseen.py", str(run), "--cache", str(root / "cache"), "--groups", "2",
                                          "--device", "cpu", "--out", str(out), *extra])
        seen_vs_unseen.main()
        return json.loads(out.read_text()), list(given)

    def key(row):  # a sequence as something hashable, whatever integer type it is stored in
        return tuple(int(t) for t in row)

    assert not marks.exists()
    with pytest.raises(SystemExit, match="doc_chunks.py"):  # says how to make the missing file
        go("--chunks", "first")
    try:
        monkeypatch.setattr(sys, "argv", ["doc_chunks.py", "--cache", str(root / "cache")])
        doc_chunks.main()
        chunk = np.load(marks)
        assert chunk.tolist() == [0, 1, 2] * 8

        first, ids = go("--chunks", "first")
        assert first["chunks"] == "first" and first["row_range"] == [0, 24] and len(first["groups"]) == 2
        used = {key(r) for r in np.concatenate(ids[1:])}
        assert len(used) == 8 and used == {key(cache.ids[i]) for i in np.flatnonzero(chunk == 0)}

        later, ids = go("--chunks", "later", "--row-range", "6", "24")
        used = {key(r) for r in np.concatenate(ids[1:])}
        assert later["chunks"] == "later" and len(used) == 8
        assert used <= {key(cache.ids[i]) for i in range(6, 24) if chunk[i] > 0}
        assert later["unseen"] == first["unseen"]

        with pytest.raises(SystemExit, match="only 4"):  # rows 12 to 23 hold four openings, eight are needed
            go("--chunks", "first", "--row-range", "12", "24")
    finally:
        marks.unlink(missing_ok=True)


def test_chunk_numbers_stops_when_the_stream_does_not_match_the_cache_toy():
    from analysis.doc_chunks import chunk_numbers, fresh_rows, rows_of

    class Tok:  # one token per character
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}

    texts = ["abcdefgh", "xy", "ijklmnopqrstu", "vwxyz", "ABCDEFGHIJ", "KLMN"]  # 2 chunks of 4, none, 3, 1, 2, 1
    stream = lambda: rows_of(Tok(), iter(texts), 4)
    word = lambda w: [ord(c) for c in w]
    rows = np.array([word(w) for w in ("abcd", "efgh", "ijkl", "mnop", "qrst", "vwxy")], np.int32)
    assert chunk_numbers(stream(), rows, 6).tolist() == [0, 1, 0, 1, 2, 0]
    assert chunk_numbers(stream(), rows, 3).tolist() == [0, 1, 0]  # stops at the cache's length
    wrong = rows.copy(); wrong[3, 0] += 1
    with pytest.raises(SystemExit, match="sequence 3"):
        chunk_numbers(stream(), wrong, 6)
    every = np.array([word(w) for w in ("abcd", "efgh", "ijkl", "mnop", "qrst", "vwxy", "ABCD", "EFGH", "KLMN", "abcd")],
                     np.int32)
    assert chunk_numbers(stream(), every, 9).tolist() == [0, 1, 0, 1, 2, 0, 0, 1, 0]
    with pytest.raises(SystemExit, match="ended after 9 of 10"):
        chunk_numbers(stream(), every, 10)

    # fresh sequences start at the first new document: a cache that stops inside "ijklmnopqrstu" skips its last chunk
    it = stream()
    chunk_numbers(it, rows, 4)
    ids, chunk = fresh_rows(it, 3)
    assert ids.tolist() == [word("vwxy"), word("ABCD"), word("EFGH")] and chunk.tolist() == [0, 0, 1]
    assert ids.dtype == np.int32
    # a cache that stops at the end of a document loses nothing
    it = stream()
    chunk_numbers(it, rows, 5)
    assert fresh_rows(it, 1)[0].tolist() == [word("vwxy")]
    it = stream()
    chunk_numbers(it, rows, 6)
    with pytest.raises(SystemExit, match="ended after 3 of 4"):
        fresh_rows(it, 4)


def test_fresh_takes_the_groups_from_the_saved_fresh_sequences_toy(on_disk, tmp_path, monkeypatch):  # noqa: F811
    """The toy text has 30 documents of three sequences: 4 held out, 8 in the cache, so 18 documents (54 sequences)
    are left to be fresh."""
    from analysis import doc_chunks, seen_vs_unseen
    root = on_disk[0]
    _, run = train_main(on_disk, tmp_path, monkeypatch, [], tokens=8 * SEQ)
    cache = ActCache(root / "cache")
    files = [root / "cache" / f for f in (doc_chunks.NAME, doc_chunks.FRESH_IDS, doc_chunks.FRESH_CHUNK)]
    given, real = [], seen_vs_unseen.evaluate

    def recording(model, layer, qn, kn, ids, **kw):
        given.append(ids.numpy().copy())
        return real(model, layer, qn, kn, ids, **kw)

    monkeypatch.setattr(seen_vs_unseen, "evaluate", recording)

    def go(*extra):
        given.clear()
        out = tmp_path / "svu.json"
        monkeypatch.setattr(sys, "argv", ["seen_vs_unseen.py", str(run), "--cache", str(root / "cache"), "--groups", "2",
                                          "--device", "cpu", "--out", str(out), *extra])
        seen_vs_unseen.main()
        return json.loads(out.read_text()), np.concatenate(given[1:])

    key = lambda row: tuple(int(t) for t in row)
    assert not any(f.exists() for f in files)
    with pytest.raises(SystemExit, match="--fresh N"):
        go("--fresh")
    try:
        monkeypatch.setattr(sys, "argv", ["doc_chunks.py", "--cache", str(root / "cache"), "--fresh", "30"])
        doc_chunks.main()
        fresh, chunk = np.load(files[1]), np.load(files[2])
        assert fresh.shape == (30, SEQ) and chunk.tolist() == [0, 1, 2] * 10
        known = {key(r) for r in cache.ids} | {key(r) for r in cache.heldout.numpy()}
        assert not known & {key(r) for r in fresh}  # nothing the run trained on or is evaluated on already

        res, used = go("--fresh")
        assert res["fresh"] is True and res["row_range"] == [0, 30] and len(res["groups"]) == 2 and "seen" not in res
        rows = np.linspace(0, 29, 8).astype(int)
        assert [key(r) for r in used] == [key(fresh[i]) for i in np.concatenate([rows[0::2], rows[1::2]])]

        res, used = go("--fresh", "--chunks", "first")
        assert res["chunks"] == "first" and {key(r) for r in used} <= {key(fresh[i]) for i in np.flatnonzero(chunk == 0)}
        assert len({key(r) for r in used}) == 8
    finally:
        for f in files:
            f.unlink(missing_ok=True)
