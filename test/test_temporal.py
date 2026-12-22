"""
Trace contracts (`agsheaf.temporal`) and the synchronization sheaf (`agsheaf.sync`).

The algebraic laws are checked on random LTL contracts and relations. They are
samples, not proofs: unlike the z3 suite there is no symbolic contract to
quantify over. Spot is not on PyPI, so the module is skipped without it.
"""
import importlib.util
import random
from pathlib import Path

import pytest
import z3

spot = pytest.importorskip("spot")

from agsheaf.contracts import Contract, Relation  # noqa: E402
from agsheaf.sync import EQUAL, SyncSheaf  # noqa: E402
from agsheaf.temporal import (TemporalContract as C, TemporalRelation as R,  # noqa: E402
                              l_equal, l_subset, lang)

X, Y = ['a', 'b'], ['c', 'd']
N = 25


def formulas(aps, n, seed):
    return [str(f) for f in spot.randltl(aps, n, seed=seed, tree_size=6)]


def samples(seed):
    """Triples (contract on X, contract on Y, relation from X to Y)."""
    fx, fy = formulas(X, 2 * N, seed), formulas(Y, 2 * N, seed + 1)
    fr = formulas(X + Y, N, seed + 2)
    for i in range(N):
        yield (C(fx[2 * i], fx[2 * i + 1], X), C(fy[2 * i], fy[2 * i + 1], Y),
               R(fr[i], X, Y))


def test_composition_is_residuated_by_quotient():
    f = formulas(X, 6 * N, 7)
    for i in range(N):
        c1, c2, c3 = (C(f[6 * i + 2 * k], f[6 * i + 2 * k + 1], X) for k in range(3))
        assert c2.compose(c3).refines(c1) == c3.refines(c1.quotient(c2))
        assert c1.compose(c1) == c1
        assert c1.compose(C('1', '1', X)) == c1
        assert c1.meet(c2).refines(c1.compose(c2))


def test_lan_is_left_adjoint_to_pullback():
    for c, d, r in samples(11):
        assert c.lan(r).refines(d) == c.refines(d.pullback(r))


def test_dual_pullback_is_left_adjoint_to_ran():
    for c, d, r in samples(23):
        assert d.dual_pullback(r).refines(c) == d.refines(c.ran(r))


def test_lan_is_oplax_and_pullback_is_lax():
    fx, fy = formulas(X, 2 * N, 31), formulas(Y, 2 * N, 32)
    for i, (c, d, r) in enumerate(samples(33)):
        c2, d2 = C(fx[2 * i], fx[2 * i + 1], X), C(fy[2 * i], fy[2 * i + 1], Y)
        assert c.compose(c2).lan(r).refines(c.lan(r).compose(c2.lan(r)))
        assert d.pullback(r).compose(d2.pullback(r)).refines(d.compose(d2).pullback(r))


def test_projection_formula_along_a_function():
    # c is a function of the trace over X, computed position by position.
    f = R('G((c <-> (a | b)) & (d <-> a))', X, Y)
    for c, d, _ in samples(41):
        assert c.compose(d.pullback(f)).lan(f) == c.lan(f).compose(d)


def test_hiding_leaves_ltl():
    # "p at every even position" is omega-regular and not LTL-definable.
    clock = C('1', 'q & G(q <-> X !q) & G(q -> p)', {'p', 'q'})
    hidden = clock.lan(R('1', {'p', 'q'}, {'p'}))
    assert l_subset(hidden.beh, lang('p & G(p -> X X p) | p'))
    assert not l_subset(lang('p & X X p'), hidden.beh)
    assert not l_subset(hidden.beh, lang('G p'))
    assert l_subset(lang('G p'), hidden.beh)


def test_eventual_delivery_composite():
    cj = C('1', 'GF send', {'send'})
    tau = C('GF send', 'G(send -> F recv)', {'send', 'recv'})
    joint = cj.lan(R('1', {'send'}, {'send', 'recv'})).compose(tau)
    hide = R('1', {'send', 'recv'}, {'recv'})
    assert joint.lan(hide) == C('1', 'GF recv', {'recv'})
    assert not joint.ran(hide).is_consistent()


# ---------------------------------------------------------------------------
# the synchronization sheaf
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def exp():
    path = Path(__file__).resolve().parents[1] / "exp" / "temporal_sync.py"
    spec = importlib.util.spec_from_file_location("temporal_sync", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pipeline_flow_discharges_assumptions(exp):
    s = exp.pipeline()
    assert not s.is_synchronized()
    assert s.converge() == 2
    assert s.is_synchronized() and s.is_suffix() and s.is_synchronized(mode=EQUAL)
    for v, goal in (('T', 'GF res'), ('S', 'GF out')):
        assert l_equal(s.contract(v).env, lang('1'))
        assert exp.implies(s.contract(v), goal)
    assert not s.collapsed() and not s.undischarged()


def test_suffix_points_are_the_synchronized_cochains(exp):
    rng = random.Random(5)
    pool = {'P': [C('1', g, {'call'}) for g in ('GF call', 'F call', '1', 'G !call')],
            'T': [C(a, 'G((qa | qb) -> F res)', {'qa', 'qb', 'res'})
                  for a in ('GF(qa | qb)', '1', 'GF qa')],
            'S': [C(a, g, {'inp', 'out'}) for a in ('GF inp', '1')
                  for g in ('G(inp -> F out)', 'GF inp & GF out', 'FG !inp')]}
    for _ in range(12):
        s = exp.pipeline()
        for v in s.nodes():
            s.nodes[v]['c'] = rng.choice(pool[v])
        assert s.is_suffix() == s.is_synchronized()
        start = s.assignment()
        s.converge()
        assert s.is_synchronized()
        assert all(s.contract(v).refines(start[v]) for v in s.nodes())


def test_private_guarantee_is_tolerated(exp):
    plain, extra = exp.pipeline(), exp.pipeline(planner_g='GF call & G(call -> X !call)')
    plain.converge(), extra.converge()
    assert extra.is_synchronized()
    assert all(extra.contract(v) == plain.contract(v) for v in ('T', 'S'))


def test_undischarged_link_transmits_top(exp):
    s = exp.pipeline(planner_g='F call')
    assert s.converge() == 0
    assert ('P', 'T') in s.undischarged()
    assert not s.collapsed()
    assert not exp.implies(s.contract('S'), 'GF out')


def test_guarantee_conflict_localizes_as_bottom(exp):
    s = exp.pipeline(summarizer=C('1', 'FG !inp & G(inp -> F out)', {'inp', 'out'}))
    s.converge()
    assert s.collapsed() == {'S': 'inconsistent'}


def test_canonical_link(exp):
    e = {'send', 'recv'}
    s = SyncSheaf()
    s.add_node('v', c=C('1', 'GF send', {'send'}))
    s.add_node('w', c=C('1', 'GF send & GF recv', e))
    s.add_link('v', 'w', None, R('1', {'send'}, e), R('1', e, e))
    link, ok = s.synthesize_link('v', 'w')
    assert ok and exp.channel('send', 'recv').refines(link)
    s.nodes['w']['c'] = C('1', 'GF recv', e)
    assert not s.synthesize_link('v', 'w')[1]


def test_quantizer_flow_on_the_z3_backend():
    """The quantizing channel: (|r|<=40, |x-r|<=5) flows to (|r|<=48, |x-r|<=3)."""
    x, y, r = z3.Ints('x y r')

    def within(e, b):
        return z3.And(e <= b, -e <= b)

    true = z3.BoolVal(True)
    s = SyncSheaf()
    s.add_node('j', c=Contract(within(r, 90), within(y - r, 2), vars=[y, r]))
    s.add_node('i', c=Contract(within(r, 40), within(x - r, 5), vars=[x, r]))
    s.add_link('j', 'i', Contract(within(y, 50), within(x - y, 1), vars=[x, y, r]),
               rel_src=Relation(true, [y, r], [x, y, r]),
               rel_tgt=Relation(true, [x, r], [x, r]),
               hide=Relation(true, [x, y, r], [x, r]))
    assert s.converge() == 1
    assert s.is_synchronized()
    assert s.contract('i') == Contract(within(r, 48), within(x - r, 3), vars=[x, r])


def test_pacti_gr1_hiding_is_sound_and_not_exact(exp):
    pytest.importorskip("pacti.iocontract.gr1_iocontract")
    from pacti.iocontract.gr1_iocontract import GR1IoContract

    def gr1(inputs, outputs, g):
        empty = {'init': [], 'inv': [], 'liv': []}
        return GR1IoContract.from_dict({
            'input_vars': inputs, 'output_vars': outputs,
            'variable_sorts': {v: 'bool' for v in inputs + outputs},
            'assumptions': empty, 'guarantees': {**empty, **g}})

    clk = gr1([], ['q', 'p'], {'init': ['q'], 'inv': ['q <-> !X(q)', 'q -> p']})
    obs = gr1(['q', 'p'], ['o'], {'inv': ['o <-> p']})
    got = exp.gr1_to_contract(clk.compose(obs, vars_to_keep=['p']).to_dict())
    full = {'q', 'p', 'o'}
    joint = exp.gr1_to_contract(clk.to_dict()).lan(R('1', {'q', 'p'}, full)).compose(
        exp.gr1_to_contract(obs.to_dict()))
    exact = joint.lan(R('1', full, {'p', 'o'}))
    assert exact.refines(got) and not got.refines(exact)
