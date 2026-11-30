from kv_sim import KV_BYTES_PER_TOKEN, contiguous, paged, run


def test_bytes_per_token():
    assert KV_BYTES_PER_TOKEN == 12288  # 2 (K,V) x 24 layers x 2 heads x 64 dims x 2 bytes


def test_paged_rounds_up_last_block_only():
    assert paged([(10, 7)], 16) == 32
    assert paged([(16, 0)], 16) == 16


def test_shared_prefix_counted_once():
    reqs = [(40, 0), (40, 0)]
    # 32 shared tokens = 2 blocks of 16 stored once, each request keeps 8 own tokens in one block
    assert paged(reqs, 16, shared_prefix=32) == 32 + 16 + 16
    assert paged(reqs, 16) == 96


def test_contiguous_reserves_full_slot():
    assert contiguous([(10, 5), (20, 5)], lambda p: 100) == 200


def test_paged_beats_contiguous_on_workload():
    rows = run()["rows"]
    assert rows["paged block 16"]["logical_per_physical"] > 0.97
    assert rows["contiguous max_model_len"]["logical_per_physical"] < rows["contiguous prompt+max_tokens"]["logical_per_physical"]
