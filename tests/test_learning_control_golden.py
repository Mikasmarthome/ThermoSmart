"""Golden control values for the learning-driven control path.

Fixed inputs (room temperature, comfort target, weather mock, priors) are run through
the real coordinator cycle with an attached Learning shadow in CONTROL mode and the real
_apply_temperature actuator path. The expected values were captured before the learned
boost was retired; removing it must not move any of them: preheat minutes, TPI
coefficients, effective target, TPI duty, TRV setpoint, control reason and the issued
service calls. A boost prior left in an old configuration is ignored.

The learning_off scenario sets the zone config flag only; the Learning switch
state is covered separately in test_learning_switch_wiring.py.
"""
from __future__ import annotations

import pytest

from custom_components.thermosmart.learning.runtime.lifecycle import LearningRuntimeMode
from tests.helpers_ha_runtime import (
    FakeStore,
    attach_shadow,
    make_dispatching_coordinator,
)

_KEYS = [
    "adaptation_mode", "effective_target", "adjusted_target", "trv_setpoint", "tpi_duty_cycle",
    "tpi_coef_int", "tpi_coef_ext", "tpi_coef_source", "preheat_minutes", "preheat_active",
    "onset_delay_min",
]


_SCENARIOS = {'priors_cold_room': {'indoor': '18.0', 'cfg': {}, 'active': True},
 'priors_near_target': {'indoor': '20.8', 'cfg': {}, 'active': True},
 'retired_boost_prior_is_ignored': {'indoor': '19.5',
                                    'cfg': {'boost_bootstrap_prior_c': 1.0},
                                    'active': True},
 'priors_mid_room': {'indoor': '19.5', 'cfg': {}, 'active': True},
 'learning_off_is_deterministic': {'indoor': '19.5',
                                   'cfg': {'learning_enabled': False, 'boost_bootstrap_prior_c': 1.0},
                                   'active': True},
 'observation_writes_nothing': {'indoor': '19.5', 'cfg': {'boost_bootstrap_prior_c': 1.0}, 'active': False}}

# the same values in both cycles
_EXPECTED = {'priors_cold_room': {'adaptation_mode': 'adaptive',
                      'effective_target': 21.0,
                      'adjusted_target': 21.0,
                      'trv_setpoint': 28.0,
                      'tpi_duty_cycle': 100.0,
                      'tpi_coef_int': 0.6,
                      'tpi_coef_ext': 0.01,
                      'tpi_coef_source': 'deterministic_baseline',
                      'preheat_minutes': 125.0,
                      'preheat_active': False,
                      'onset_delay_min': 5.0,
                      'control_reason': 'schedule',
                      'calls': [('set_temperature', 28.0)]},
 'priors_near_target': {'adaptation_mode': 'adaptive',
                        'effective_target': 21.0,
                        'adjusted_target': 21.0,
                        'trv_setpoint': 22.8,
                        'tpi_duty_cycle': 23.0,
                        'tpi_coef_int': 0.6,
                        'tpi_coef_ext': 0.01,
                        'tpi_coef_source': 'deterministic_baseline',
                        'preheat_minutes': 0.0,
                        'preheat_active': False,
                        'onset_delay_min': 5.0,
                        'control_reason': 'schedule',
                        'calls': [('set_temperature', 23.0)]},
 'retired_boost_prior_is_ignored': {'adaptation_mode': 'adaptive',
                                    'effective_target': 21.0,
                                    'adjusted_target': 21.0,
                                    'trv_setpoint': 28.0,
                                    'tpi_duty_cycle': 100.0,
                                    'tpi_coef_int': 0.6,
                                    'tpi_coef_ext': 0.01,
                                    'tpi_coef_source': 'deterministic_baseline',
                                    'preheat_minutes': 65.0,
                                    'preheat_active': False,
                                    'onset_delay_min': 5.0,
                                    'control_reason': 'schedule',
                                    'calls': [('set_temperature', 28.0)]},
 'priors_mid_room': {'adaptation_mode': 'adaptive',
                     'effective_target': 21.0,
                     'adjusted_target': 21.0,
                     'trv_setpoint': 28.0,
                     'tpi_duty_cycle': 100.0,
                     'tpi_coef_int': 0.6,
                     'tpi_coef_ext': 0.01,
                     'tpi_coef_source': 'deterministic_baseline',
                     'preheat_minutes': 65.0,
                     'preheat_active': False,
                     'onset_delay_min': 5.0,
                     'control_reason': 'schedule',
                     'calls': [('set_temperature', 28.0)]},
 'learning_off_is_deterministic': {'adaptation_mode': 'deterministic',
                                   'effective_target': 21.0,
                                   'adjusted_target': 21.0,
                                   'trv_setpoint': 28.0,
                                   'tpi_duty_cycle': 100.0,
                                   'tpi_coef_int': 0.6,
                                   'tpi_coef_ext': 0.01,
                                   'tpi_coef_source': 'deterministic_baseline',
                                   'preheat_minutes': 65.0,
                                   'preheat_active': False,
                                   'onset_delay_min': 5.0,
                                   'control_reason': 'schedule',
                                   'calls': [('set_temperature', 28.0)]},
 'observation_writes_nothing': {'adaptation_mode': 'shadow_only',
                                'effective_target': 21.0,
                                'adjusted_target': 21.0,
                                'trv_setpoint': 28.0,
                                'tpi_duty_cycle': 100.0,
                                'tpi_coef_int': 0.6,
                                'tpi_coef_ext': 0.01,
                                'tpi_coef_source': 'deterministic_baseline',
                                'preheat_minutes': 65.0,
                                'preheat_active': False,
                                'onset_delay_min': 5.0,
                                'control_reason': 'schedule',
                                'calls': []}}


async def _run(scenario: dict) -> list[dict]:
    coord = make_dispatching_coordinator(
        {"schedule_enabled": False, **scenario["cfg"]}, indoor=scenario["indoor"]
    )
    coord.set_active_control(scenario["active"])
    shadow = attach_shadow(coord, mode=LearningRuntimeMode.CONTROL, store=FakeStore())
    await shadow.async_setup()
    cycles = []
    for _ in range(2):
        zone = (await coord._async_update_data())["zone"]
        row = {key: getattr(zone.get(key), "value", zone.get(key)) for key in _KEYS}
        row["control_reason"] = coord._control_reason(zone)
        row["calls"] = [(c["service"], c["data"].get("temperature")) for c in coord._service_calls]
        coord._service_calls.clear()
        cycles.append(row)
    return cycles


@pytest.mark.parametrize("name", sorted(_SCENARIOS))
async def test_control_values_match_the_golden_snapshot(name):
    assert await _run(_SCENARIOS[name]) == [_EXPECTED[name]] * 2


def test_golden_scenarios_cover_observation():
    assert not _EXPECTED["observation_writes_nothing"]["calls"]
