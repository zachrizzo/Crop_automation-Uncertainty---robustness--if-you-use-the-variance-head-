from greenhouse_sim.core.constraints import ConstraintsConfig, check_constraints


def test_constraints_flags():
    cfg = ConstraintsConfig(ppfd_max=1000.0, temp_min_c=15.0, temp_max_c=35.0, max_co2_ppm=1200.0)
    violated, which, penalty = check_constraints(10.0, 80.0, 1300.0, 1200.0, 1, cfg)
    assert violated
    assert "temp_min" in which and "co2_max" in which and "ppfd_max" in which
    assert penalty < 0


