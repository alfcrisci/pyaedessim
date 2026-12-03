import math

import numpy as np
import pandas as pd
import pytest

from pyaedessim.rates import trans_rates, mortality_rate, develop_rate
from pyaedessim.daylength import day_length
from pyaedessim.diapause import flag_inib, diapause_emergency, diapause_induction
from pyaedessim.meteo import drydaycons, weigthdry


def test_trans_rates_ovideposition_matches_formula():
    tair = 24.0
    expected = 1 / ((0.046 * tair**2) - (2.770 * tair) + 45.300)
    assert trans_rates(tair=tair, transition="Ovideposition") == pytest.approx(expected)


def test_trans_rates_unknown_transition_raises():
    with pytest.raises(ValueError):
        trans_rates(transition="Nope")


def test_mortality_rate_eggs_floor():
    # far from the temperature optimum, mortality should hit the 0.05 floor
    m = mortality_rate(tair=24, twater=25, urel=60, stage="Eggs")
    assert m >= 0.05


def test_mortality_rate_diapausant_requires_tmin():
    with pytest.raises(ValueError):
        mortality_rate(stage="Diapausant Eggs")
    assert mortality_rate(stage="Diapausant Eggs", tmin=5) == 0.0
    assert mortality_rate(stage="Diapausant Eggs", tmin=-20) == 100.0


def test_day_length_summer_solstice_northern_hemisphere_is_long():
    res = day_length(["2024-06-21"], lon=11.27, lat=43.5)
    assert res.daylength[0] > 14.0  # Florence, June: long day


def test_day_length_winter_solstice_is_short():
    res = day_length(["2024-12-21"], lon=11.27, lat=43.5)
    assert res.daylength[0] < 10.0


def test_flag_inib_thresholds():
    assert flag_inib(n_larvae=None) == 0
    assert flag_inib(n_larvae=100, vol_water=1000, critical_density=72) == 1
    assert flag_inib(n_larvae=10, vol_water=1000, critical_density=72) == 0


def test_drydaycons_basic_sequence():
    # wet, dry, dry, dry, wet
    prec = np.array([10, 0, 0, 0, 10])
    res = drydaycons(prec, tresh=1)
    np.testing.assert_array_equal(res, [0, 1, 2, 3, 0])


def test_weigthdry_zero_drylength():
    res = weigthdry(np.array([0]), tresh=5)
    assert res[0] == pytest.approx(0.0)


def test_diapause_emergency_returns_bounded_probabilities():
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    result = diapause_emergency(dates, lon=11.27, lat=43.5, jdmax=110, varjd=15)
    assert result.emergency.min() >= 0
    assert result.emergency.max() <= 1
    assert len(result.emergency) == len(dates)


def test_diapause_emergency_rain_gate_holds_without_rain():
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    precip_none = np.zeros(len(dates))
    result = diapause_emergency(
        dates, lon=11.27, lat=43.5, jdmax=110, varjd=15,
        precip=precip_none, require_rain=True,
    )
    assert result.emergency.sum() == pytest.approx(0.0)


def test_diapause_emergency_rain_gate_shifts_mass_to_first_rain_day():
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    precip = np.zeros(len(dates))
    rain_day_idx = 85  # ~26 March, well inside the default jdmax=110 window
    precip[rain_day_idx] = 10.0
    result = diapause_emergency(
        dates, lon=11.27, lat=43.5, jdmax=110, varjd=15,
        precip=precip, require_rain=True,
    )
    assert result.emergency.sum() == pytest.approx(1.0, rel=1e-6)
    first_active = np.argmax(result.emergency > 0)
    assert dates[first_active] == dates[rain_day_idx]


def test_diapause_emergency_rain_gate_requires_precip_argument():
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    with pytest.raises(ValueError):
        diapause_emergency(dates, lon=11.27, lat=43.5, require_rain=True)


def test_water_balance_dries_out_without_rain():
    from pyaedessim.waterbalance import WaterBalance
    dates = pd.date_range("2024-06-01", "2024-08-31", freq="D")
    tmed = np.full(len(dates), 28.0)
    precip = np.zeros(len(dates))
    wb = WaterBalance.simulate(
        dates, tmed, precip, capacity_ml=1000, catchment_area_cm2=100, initial_fraction=1.0,
    )
    assert wb.volume[0] < 1000  # already evaporating on day 1
    assert wb.volume[-1] < wb.volume[0]  # monotonically drying out
    assert wb.volume.min() >= 0


def test_water_balance_refills_with_rain_capped_at_capacity():
    from pyaedessim.waterbalance import WaterBalance
    dates = pd.date_range("2024-06-01", "2024-06-10", freq="D")
    tmed = np.full(len(dates), 20.0)
    precip = np.zeros(len(dates))
    precip[5] = 100.0  # big storm
    wb = WaterBalance.simulate(
        dates, tmed, precip, capacity_ml=500, catchment_area_cm2=50, initial_fraction=0.1,
    )
    assert wb.volume[5] > wb.volume[4]  # jumps up after the storm
    assert wb.volume.max() <= 500  # never exceeds capacity


def test_water_balance_min_fraction_never_dries_below_floor():
    from pyaedessim.waterbalance import WaterBalance
    dates = pd.date_range("2024-06-01", "2024-09-30", freq="D")
    tmed = np.full(len(dates), 30.0)  # hot, high evaporation
    precip = np.zeros(len(dates))  # no rain all summer
    wb = WaterBalance.simulate(
        dates, tmed, precip, capacity_ml=1000, catchment_area_cm2=100,
        initial_fraction=1.0, min_fraction=0.10,
    )
    assert wb.volume.min() == pytest.approx(100.0)  # 10% of 1000
    assert wb.volume[-1] == pytest.approx(100.0)  # stays at the floor, not below


def test_biomodel_step_blocks_hatching_when_dry():
    import pyaedessim as pa
    from pyaedessim.watermodel import IdentityWaterModel
    from pyaedessim.ode_model import biomodel_step

    dates = pd.date_range("2024-06-01", "2024-06-05", freq="D")
    tmed = np.full(len(dates), 25.0)
    precip = np.zeros(len(dates))
    df = pd.DataFrame(dict(dates=dates, tmed=tmed, tmax=tmed + 5, tmin=tmed - 5, rhum=60.0, prec=precip))
    meteo = pa.MeteoData.from_dataframe(df, lat=44.5, lon=11.3, elevation=50)
    container = pa.BioContainer(nrecipients=1, lat=44.5, lon=11.3, watermodel=IdentityWaterModel())
    biometeo = pa.BioMeteo.build(meteo, container, startday=1, datemax=110, varjd=15)

    pop_dry = pa.BioPopulation(eggs=1000, larvae=0, pupae=0, adults=0, eggs_diap=0)
    pop_wet = pop_dry.copy()
    params = pa.BioParameters()

    biomodel_step(biometeo, 1, pop_dry, params, container, stochastic=False, water_volume_today=0.0)
    biomodel_step(biometeo, 1, pop_wet, params, container, stochastic=False, water_volume_today=1000.0)

    # dry day: no larvae should have appeared from hatching
    assert pop_dry.larvae == 0.0
    # wet day: some hatching should have occurred
    assert pop_wet.larvae > 0.0


def test_biomodel_step_dry_threshold_derives_from_container_min_fraction():
    import pyaedessim as pa
    from pyaedessim.watermodel import IdentityWaterModel
    from pyaedessim.ode_model import biomodel_step

    dates = pd.date_range("2024-06-01", "2024-06-05", freq="D")
    tmed = np.full(len(dates), 25.0)
    precip = np.zeros(len(dates))
    df = pd.DataFrame(dict(dates=dates, tmed=tmed, tmax=tmed + 5, tmin=tmed - 5, rhum=60.0, prec=precip))
    meteo = pa.MeteoData.from_dataframe(df, lat=44.5, lon=11.3, elevation=50)
    # a "tombino": 10% residual floor of a 1000 mL capacity -> 100 mL threshold
    container = pa.BioContainer(
        nrecipients=1, capacity=1000.0, min_fraction=0.10, lat=44.5, lon=11.3,
        watermodel=IdentityWaterModel(),
    )
    biometeo = pa.BioMeteo.build(meteo, container, startday=1, datemax=110, varjd=15)

    pop_at_floor = pa.BioPopulation(eggs=1000, larvae=0, pupae=0, adults=0, eggs_diap=0)
    pop_above_floor = pop_at_floor.copy()
    params = pa.BioParameters()

    # no explicit dry_threshold_ml passed -> derived as 0.10 * 1000 = 100 mL
    biomodel_step(biometeo, 1, pop_at_floor, params, container, stochastic=False, water_volume_today=100.0)
    biomodel_step(biometeo, 1, pop_above_floor, params, container, stochastic=False, water_volume_today=101.0)

    assert pop_at_floor.larvae == 0.0      # sitting exactly at the floor: blocked
    assert pop_above_floor.larvae > 0.0    # a hair above the floor: hatching resumes


def test_diapause_induction_zero_outside_window():
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    induction = diapause_induction(dates, lon=11.27, lat=43.5)
    jd = dates.dayofyear.to_numpy()
    assert np.all(induction[jd < 237] == 0)
    assert np.all(induction[jd > 350] == 0)
