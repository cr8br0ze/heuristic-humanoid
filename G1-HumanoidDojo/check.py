"""Exercise the public policy on deterministic sensor inputs. No scene is required."""

from pathlib import Path

import numpy as np

from policy import JOINTS, NEUTRAL, Policy


def run():
    policy = Policy("Pick up the cardboard box from the table.")
    observation = np.r_[NEUTRAL, 0, 0, -1].astype("<f4")
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    commands = []
    requests = []

    for tick in range(150):
        if policy.need_rgb:
            assert tick >= 100 and tick % 10 == 0
            requests.append(tick)
        motors = policy(observation, image if policy.need_rgb else None)
        assert motors.shape == (len(JOINTS), 5) == (43, 5)
        assert motors.dtype == np.float64 and np.isfinite(motors).all()
        commands.append(motors)

    assert requests and policy.fault is None
    return np.stack(commands), requests


if __name__ == "__main__":
    motors, requests = run()
    repeated, repeated_requests = run()
    assert requests == repeated_requests
    np.testing.assert_array_equal(motors, repeated)
    size = Path(__file__).with_name("policy.py").stat().st_size
    print(f"policy.py  {size:,} bytes")
    print(f"{len(motors)} ticks  |  {len(JOINTS)} motors  |  {len(requests)} RGB requests")
    print("Reset and interface checks passed.")
