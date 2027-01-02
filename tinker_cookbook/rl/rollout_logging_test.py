import json
from pathlib import Path
from typing import cast

import numpy as np
import tinker

from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.rl.rollout_logging import write_rollout_summaries_jsonl
from tinker_cookbook.rl.types import Logs, Metrics, Trajectory, TrajectoryGroup, Transition


def test_write_rollout_summaries_jsonl_handles_numpy_scalars(tmp_path: Path):
    transition = Transition(
        ob=tinker.ModelInput.from_ints([101, 102, 103, 104, 105]),
        ac=TokensWithLogprobs(tokens=[1, 2, 3], maybe_logprobs=[-0.1, -0.2, -0.3]),
        reward=cast(float, np.float32(0.25)),
        episode_done=True,
        metrics=cast(Metrics, {"score": np.float32(1.5)}),
        logs=cast(Logs, {"rank": np.int64(2)}),
    )
    trajectory = Trajectory(transitions=[transition], final_ob=tinker.ModelInput.from_ints([1] * 8))
    trajectory_group = TrajectoryGroup(
        trajectories_G=[trajectory],
        final_rewards_G=[cast(float, np.float32(0.75))],
        metrics_G=[cast(Metrics, {"traj_metric": np.float32(3.0)})],
    )
    output_path = tmp_path / "rollouts.jsonl"

    write_rollout_summaries_jsonl(
        output_path,
        split="train",
        iteration=1,
        trajectory_groups_P=[trajectory_group],
        taglist_P=[["unit-test"]],
        sampling_client_steps_P=[7],
    )

    record = json.loads(output_path.read_text().strip())
    assert record["iteration"] == 1
    assert record["sampling_client_step"] == 7
    assert record["total_reward"] == 1.0
    assert record["final_reward"] == 0.75
    assert record["steps"][0]["reward"] == 0.25
    assert record["steps"][0]["metrics"]["score"] == 1.5
    assert record["steps"][0]["logs"]["rank"] == 2


def test_json_safe_handles_subclasses_non_str_keys_and_fallbacks():
    from collections import OrderedDict

    from tinker_cookbook.rl.rollout_logging import _json_safe

    class _MyStr(str):
        pass

    class _MyInt(int):
        pass

    class _GoodItem:
        def item(self):
            return 42

    class _BadItem:
        def item(self):
            raise ValueError("cannot convert")

        def __str__(self) -> str:
            return "bad-item"

    # Plain primitives and subclasses
    assert _json_safe(None) is None
    assert _json_safe(True) is True
    assert _json_safe(3.5) == 3.5
    assert _json_safe("abc") == "abc"
    assert isinstance(_json_safe(_MyInt(7)), _MyInt)

    # Non-str keys, str subclass keys, and key collisions produce plain str keys
    d = {_MyStr("k"): 1, 2: [3, (4, 5)], "2": 99}
    out = _json_safe(d)
    assert type(out) is dict
    assert out is not d
    assert out == {"k": 1, "2": 99}
    assert all(type(k) is str for k in out)
    assert out["k"] == 1
    assert out["2"] == 99
    assert _json_safe({"k": [3, (4, 5)]}) == {"k": [3, [4, 5]]}

    # Dict subclass
    od = OrderedDict([("a", (1, 2)), (3, _GoodItem()), ("bad", _BadItem())])
    out_od = _json_safe(od)
    assert type(out_od) is dict
    assert out_od == {"a": [1, 2], "3": 42, "bad": "bad-item"}

    # Empty containers return fresh copies
    empty_d = {}
    empty_l: list[int] = []
    assert _json_safe(empty_d) == {} and _json_safe(empty_d) is not empty_d
    assert _json_safe(empty_l) == [] and _json_safe(empty_l) is not empty_l
    assert _json_safe(()) == []


def test_serialize_rollout_summaries_multichunk_multimodal_and_no_aliasing():
    from tinker_cookbook.rl.rollout_logging import serialize_rollout_summaries

    img_chunk = tinker.types.ImageChunk(data=b"img", format="png", expected_tokens=16)
    multi_ob = tinker.ModelInput(chunks=[tinker.EncodedTextChunk(tokens=[1, 2, 3]), img_chunk])
    empty_ob = tinker.ModelInput.empty()
    shared_metrics: Metrics = {"acc": 1.0}
    shared_logs = cast(Logs, {"nested": {"x": [1, 2]}})

    t1 = Trajectory(
        transitions=[
            Transition(
                ob=multi_ob,
                ac=TokensWithLogprobs(tokens=[4, 5], maybe_logprobs=[-0.1, -0.2]),
                reward=0.5,
                episode_done=False,
                metrics=shared_metrics,
                logs=shared_logs,
            ),
            Transition(
                ob=empty_ob,
                ac=TokensWithLogprobs(tokens=[6], maybe_logprobs=[-0.3]),
                reward=0.25,
                episode_done=True,
                metrics=shared_metrics,
                logs=shared_logs,
            ),
        ],
        final_ob=tinker.ModelInput.from_ints([1, 2, 3, 4, 5, 6]),
    )
    t2 = Trajectory(
        transitions=[
            Transition(
                ob=tinker.ModelInput.from_ints([9]),
                ac=TokensWithLogprobs(tokens=[10], maybe_logprobs=[-0.4]),
                reward=1.0,
                episode_done=True,
            )
        ],
        final_ob=empty_ob,
    )
    group = TrajectoryGroup(
        trajectories_G=[t1, t2],
        final_rewards_G=[0.25, 0.0],
        metrics_G=[{"g": 1}, {"g": 2}],
    )

    records = serialize_rollout_summaries(
        split="train",
        iteration=3,
        trajectory_groups_P=[group],
        taglist_P=[["env-a"]],
    )
    assert len(records) == 2
    assert records[0]["steps"][0]["ob_len"] == 19
    assert records[0]["steps"][1]["ob_len"] == 0
    assert records[0]["final_ob_len"] == 6
    assert records[1]["final_ob_len"] == 0
    assert records[0]["tags"] == ["env-a"]
    assert records[0]["tags"] is not records[1]["tags"]
    assert records[0]["steps"][0]["metrics"] is not shared_metrics
    assert records[0]["steps"][0]["logs"] is not shared_logs
