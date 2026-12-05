from vllm_ascend.ops.qwen_notify_ranges import layer_ranges


def test_capture_71865_range_pairs():
    names = []
    active = None
    for index in range(64):
        incoming, outgoing, cache = layer_ranges(index)
        if index == 0:
            active = incoming
        if index % 4 != 3:
            assert active == incoming
            names.append(incoming)
        else:
            assert active is None
            names.append(cache)
        active = outgoing
    assert active is None
    assert len(set(names)) == len(names) == 64
