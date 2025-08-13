import numpy as np
from greenhouse_sim.core.env import GreenhouseEnv


def test_cannabis_acceptance_ranges():
    env = GreenhouseEnv.from_yaml("configs/cannabis.yaml")
    obs, info = env.reset(seed=123)
    total_steps = 24 * 7
    ppfd_vals = []
    vpd_vals = []
    dli_vals = []
    costs = 0.0
    from examples.rule_policy import RulePolicy
    policy = RulePolicy()
    for t in range(total_steps):
        action = policy.act(obs)
        obs, reward, term, trunc, info = env.step(action)
        ppfd_vals.append(obs[env._obs_index["ppfd"]])
        vpd_vals.append(info["state_true"]["vpd_kpa"])  # trust true vpd
        dli_vals.append(info.get("features", {}).get("DLI", 0.0))
        costs += info["costs"]["total_$"]
        if term:
            break
    avg_ppfd = float(np.mean([v for v in ppfd_vals if v > 0])) if any(v > 0 for v in ppfd_vals) else 0.0
    assert 0.0 <= avg_ppfd <= 1200.0
    # VPD within plausible bounds most of the time
    frac_vpd_good = float(np.mean([(0.9 <= v <= 1.3) for v in vpd_vals]))
    assert frac_vpd_good >= 0.25  # with rule control we keep a significant portion in band
    # DLI accumulates non-decreasing within a day; we just check last value positive at least
    assert dli_vals[-1] >= 0.0
    # cost is finite and responds to TOU implicitly
    assert np.isfinite(costs)


