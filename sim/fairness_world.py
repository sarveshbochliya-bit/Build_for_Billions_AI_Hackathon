"""Synthetic fairness-audit worlds (offline only). Gender and region live in a SEPARATE dict keyed by case_id; they are
never added to the case that a policy sees, exactly as the official production schema excludes them.

Scenarios (what the audit should be able to detect):
  null              gender and region independent of everything. Nothing to find: checks the audit's false-alarm rate.
  region_tier       region is correlated with city tier (and so with income). Real differences in capacity, no bias.
  true_gap          women truly have 15% lower income AND 15% lower repayment capacity. A legitimate difference.
  measurement_gap   women's DECLARED income is 15% lower, but their true capacity is unchanged (e.g. income that is
                    under-recorded). A policy that trusts declared income treats equal capacity unequally: the unfair case.
"""
import random

from sim import world

GENDERS = ['female', 'male']
REGIONS = ['north', 'south', 'east', 'west', 'north-east']
FEMALE_SHARE = 0.42
SCENARIOS = ('null', 'region_tier', 'true_gap', 'measurement_gap')
GAP = 0.85

_REGION_BY_TIER = {                      # P(region | city_tier), used only in the region_tier scenario
    1: [0.25, 0.25, 0.10, 0.38, 0.02],
    2: [0.25, 0.25, 0.15, 0.30, 0.05],
    3: [0.25, 0.22, 0.25, 0.20, 0.08],
    4: [0.28, 0.16, 0.28, 0.10, 0.18],
}


def _round1000(x):
    return int(round(x / 1000.0)) * 1000


def build(n, family, scenario, seed, scale=1.0):
    """Return (cases_with_truth, attrs) where attrs maps case_id -> {'gender': ..., 'region': ...}."""
    if scenario not in SCENARIOS:
        raise ValueError('unknown scenario %r' % scenario)
    rng = random.Random(seed)                      # main stream: identical to world.generate_population's
    arng = random.Random(seed + 777)               # separate stream: attributes never disturb the main generator
    names = list(world.ARCHETYPES)
    weights = [world.POP_WEIGHTS[a] for a in names]
    cases, attrs = [], {}
    for i in range(n):
        gender = 'female' if arng.random() < FEMALE_SHARE else 'male'
        archetype = world._wchoice(rng, names, weights)
        # true_gap: lower income is a fact about the borrower, so loan sizes, requests and capacity all follow it
        mult = GAP if (scenario == 'true_gap' and gender == 'female') else 1.0
        case, _ = world.generate_case(rng, archetype, family, scale, income_mult=mult)
        case['case_id'] = 'POP-%05d' % (i + 1)
        probs = _REGION_BY_TIER[case['profile']['city_tier']] if scenario == 'region_tier' else [0.2] * 5
        attrs[case['case_id']] = {'gender': gender, 'region': world._wchoice(arng, REGIONS, probs)}
        if gender == 'female' and scenario == 'measurement_gap':
            # declared income is under-recorded; everything else (history, request, truth) stays as generated
            case['profile']['declared_income'] = max(0, _round1000(case['profile']['declared_income'] * GAP))
        cases.append(case)
    return cases, attrs
