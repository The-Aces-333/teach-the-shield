import argparse

import pytest

from train import add_shield_schedule_args, resolve_shield_schedule, shield_p


def _args(*argv):
    p = argparse.ArgumentParser()
    p.add_argument("--shield-anneal-steps", type=int, default=0)
    add_shield_schedule_args(p)
    return p.parse_args(list(argv))


def test_constant_shield_without_schedule():
    assert shield_p(0, 0, 0) == 1.0
    assert shield_p(10_000_000, 0, 0) == 1.0


def test_linear_anneal_from_start():
    assert shield_p(0, 0, 100) == 1.0
    assert shield_p(50, 0, 100) == pytest.approx(0.5)
    assert shield_p(100, 0, 100) == 0.0
    assert shield_p(500, 0, 100) == 0.0


def test_warmup_then_smooth():
    assert shield_p(199, 200, 100) == 1.0
    assert shield_p(250, 200, 100) == pytest.approx(0.5)
    assert shield_p(300, 200, 100) == 0.0


def test_sudden_switch_off():
    a = _args("--shield-off-after", "1000")
    resolve_shield_schedule(a)
    assert (a.shield_warmup_steps, a.shield_anneal_steps) == (1000, 1)
    assert shield_p(999, a.shield_warmup_steps, a.shield_anneal_steps) == 1.0
    assert shield_p(1000, a.shield_warmup_steps, a.shield_anneal_steps) == 1.0  # last step with shield
    assert shield_p(1001, a.shield_warmup_steps, a.shield_anneal_steps) == 0.0


def test_sudden_and_anneal_are_exclusive():
    a = _args("--shield-off-after", "1000", "--shield-anneal-steps", "50")
    with pytest.raises(SystemExit):
        resolve_shield_schedule(a)
