from greenhouse_sim.core.physics import Psychrometrics


def test_vpd_bounds():
    assert Psychrometrics.vpd_kpa(25.0, 100.0) == 0.0
    vpd = Psychrometrics.vpd_kpa(25.0, 50.0)
    assert 0.0 < vpd < 5.0


