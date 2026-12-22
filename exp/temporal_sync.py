"""
Temporal contract synchronization over shared abstractions.

A pipeline of three reactive agents, linked by eventual-delivery channels, is
synchronized by the harmonic flow of `agsheaf.sync.SyncSheaf` over the
omega-regular contracts of `agsheaf.temporal`.

    P (planner) --tau_PT--> T (tool) --tau_TS--> S (summarizer)

    P    {call}             true       =>  GF call
    T    {qa, qb, res}      GF(qa|qb)  =>  G((qa|qb) -> F res)
    S    {inp, out}         GF inp     =>  G(inp -> F out)
    tau  {x, y}             GF x       =>  G(x -> F y)

The tool agent distinguishes two kinds of request, qa and qb. Its interface with
the planner sees only the coarse proposition req, through the abstraction
G(req <-> (qa | qb)).

Run with `python exp/temporal_sync.py`. Section 6 needs Pacti >= 0.4.0 and is
skipped without it.
"""
import time

import spot

from agsheaf.sync import DOWNSTREAM, EQUAL, SyncSheaf
from agsheaf.temporal import (TemporalContract as C, TemporalRelation as R,
                              l_equal, l_subset, lang)

NAMES = ['GF recv', 'GF req', 'GF res', 'GF inp', 'GF out', 'GF call',
         'GF(qa | qb)', 'GF inp -> GF out', 'GF(qa | qb) -> GF res',
         'F call', 'G !call', 'FG !inp']


def channel(x: str, y: str) -> C:
    """Eventual delivery from x to y, assuming x recurs."""
    return C(f'GF {x}', f'G({x} -> F {y})', {x, y})


def pipeline(planner_g: str = 'GF call', summarizer: C = None) -> SyncSheaf:
    s = SyncSheaf()
    s.add_node('P', c=C('1', planner_g, {'call'}))
    s.add_node('T', c=C('GF(qa | qb)', 'G((qa | qb) -> F res)', {'qa', 'qb', 'res'}))
    s.add_node('S', c=summarizer or C('GF inp', 'G(inp -> F out)', {'inp', 'out'}))
    s.add_link('P', 'T', channel('call', 'req'),
               rel_src=R('1', {'call'}, {'call', 'req'}),
               rel_tgt=R('G(req <-> (qa | qb))', {'qa', 'qb', 'res'}, {'req'}),
               hide=R('1', {'call', 'req'}, {'req'}))
    s.add_link('T', 'S', channel('res', 'inp'),
               rel_src=R('1', {'qa', 'qb', 'res'}, {'res', 'inp'}),
               rel_tgt=R('1', {'inp', 'out'}, {'inp'}),
               hide=R('1', {'res', 'inp'}, {'inp'}))
    return s


def implies(c: C, ltl: str) -> bool:
    """Whether every permitted behavior of `c` satisfies `ltl`."""
    return l_subset(c.beh, lang(ltl))


def show(s: SyncSheaf):
    for v in s.nodes():
        c = s.contract(v)
        print(f"    {v}: {c.describe(NAMES)}   "
              f"[{c.env.num_states()}+{c.beh.num_states()} states]")
    for v, w in s.edges():
        print(f"    {v}->{w}: source view {s.source_view(v, w, s.contract(v)).describe(NAMES)},"
              f" target view {s.target_view(v, w, s.contract(w)).describe(NAMES)}")


def section(title):
    print(f"\n== {title}")


def main():
    section("1. Eventual delivery: lan_pi(tau || C_j)")
    cj = C('1', 'GF send', {'send'})
    tau = C('GF send', 'G(send -> F recv)', {'send', 'recv'})
    up = R('1', {'send'}, {'send', 'recv'})
    hide = R('1', {'send', 'recv'}, {'recv'})
    joint = cj.lan(up).compose(tau)
    print("    hidden by lan:", joint.lan(hide).describe(NAMES),
          "| equals (true, GF recv):", joint.lan(hide) == C('1', 'GF recv', {'recv'}))
    print("    hidden by ran:", joint.ran(hide).describe(NAMES))

    section("2. Nominal pipeline")
    s = pipeline()
    print("  initial, synchronized:", s.is_synchronized())
    show(s)
    t0 = time.time()
    steps = s.converge()
    print(f"  after {steps} steps ({time.time() - t0:.2f} s), synchronized:",
          s.is_synchronized(), "| suffix point:", s.is_suffix())
    show(s)
    print("    T admits every environment:", l_equal(s.contract('T').env, lang('1')),
          "| T guarantees GF res:", implies(s.contract('T'), 'GF res'))
    print("    S admits every environment:", l_equal(s.contract('S').env, lang('1')),
          "| S guarantees GF out:", implies(s.contract('S'), 'GF out'))
    print("    equality mode is also satisfied:", s.is_synchronized(mode=EQUAL))

    section("3. Abstraction tolerance")
    a = pipeline(planner_g='GF call & G(call -> X !call)')
    a.converge()
    print("    P also guarantees G(call -> X !call); interfaces synchronized:",
          a.is_synchronized())
    print("    limits at T and S unchanged:",
          a.contract('T') == s.contract('T'), a.contract('S') == s.contract('S'))
    b = pipeline()
    b.nodes['T']['c'] = C('GF qa', 'G(qa -> F res)', {'qa', 'qb', 'res'})
    b.converge()
    print("    T assumes GF qa, finer than the interface: T guarantees GF res:",
          implies(b.contract('T'), 'GF res'),
          "| edges that transmit top:", b.undischarged())

    section("4. Faults")
    f = pipeline(planner_g='F call')
    steps = f.converge()
    print(f"  P guarantees only F call: {steps} steps, collapsed nodes: {f.collapsed()}")
    print("    edges whose link assumption is not discharged:", f.undischarged())
    print("    T still assumes GF(qa | qb):",
          l_equal(f.contract('T').env, lang('GF(qa | qb)')),
          "| S guarantees GF out:", implies(f.contract('S'), 'GF out'))
    g = pipeline(summarizer=C('1', 'FG !inp & G(inp -> F out)', {'inp', 'out'}))
    steps = g.converge()
    print(f"  S requires its input to stop (FG !inp): {steps} steps,"
          f" collapsed nodes: {g.collapsed()}")

    section("5. Link synthesis by quotient")
    k = SyncSheaf()
    k.add_node('v', c=C('1', 'GF send', {'send'}))
    k.add_node('w', c=C('1', 'GF recv', {'recv'}))
    e = {'send', 'recv'}
    k.add_link('v', 'w', None, R('1', {'send'}, e), R('1', {'recv'}, e))
    link, ok = k.synthesize_link('v', 'w')
    print("    canonical link from GF send to GF recv:",
          link.describe(['GF send', 'GF send -> GF recv']), "| synchronizes:", ok)
    print("    eventual delivery refines it:", channel('send', 'recv').refines(link))
    print("    one-sided condition lan_v(x_v) || link <= lan_w(x_w):",
          k.contract('v').lan(R('1', {'send'}, e)).compose(link).refines(
              k.contract('w').lan(R('1', {'recv'}, e))))
    k.nodes['w']['c'] = C('1', 'GF send & GF recv', e)
    k.edges['v', 'w']['rel_tgt'] = R('1', e, e)
    link, ok = k.synthesize_link('v', 'w')
    print("    to a monitor of both propositions, (true, GF send & GF recv):",
          link.describe(['GF send', 'GF send -> GF recv']), "| synchronizes:", ok)

    section("6. Pacti GR(1) hiding against exact hiding")
    try:
        pacti_comparison()
    except ImportError:
        print("    skipped: Pacti >= 0.4.0 is not installed")


def gr1_to_contract(d: dict) -> C:
    """The trace semantics of a Pacti GR(1) contract dictionary."""
    def leg(b):
        parts = ([f"({p})" for p in b['init']] + [f"G({p})" for p in b['inv']]
                 + [f"GF({p})" for p in b['liv']])
        return ' & '.join(parts).replace(' = ', ' <-> ') or '1'
    return C(leg(d['assumptions']), leg(d['guarantees']),
             set(d['input_vars']) | set(d['output_vars']))


def pacti_comparison():
    from pacti.iocontract.gr1_iocontract import GR1IoContract

    def gr1(inputs, outputs, a=None, g=None):
        empty = {'init': [], 'inv': [], 'liv': []}
        return GR1IoContract.from_dict({
            'input_vars': inputs, 'output_vars': outputs,
            'variable_sorts': {v: 'bool' for v in inputs + outputs},
            'assumptions': {**empty, **(a or {})}, 'guarantees': {**empty, **(g or {})}})

    # (a) one-step delivery; G(send -> F recv) is not a GR(1) guarantee.
    snd = gr1([], ['send'], g={'liv': ['send']})
    chn = gr1(['send'], ['recv'], a={'liv': ['send']}, g={'inv': ['send -> X(recv)']})
    got = gr1_to_contract(snd.compose(chn).to_dict())
    exact = (gr1_to_contract(snd.to_dict()).lan(R('1', {'send'}, {'send', 'recv'}))
             .compose(gr1_to_contract(chn.to_dict()))
             .lan(R('1', {'send', 'recv'}, {'recv'})))
    print("    delivery: Pacti", got.describe(NAMES), "| exact", exact.describe(NAMES),
          "| equal:", got == exact)

    # (b) a hidden clock q; "p at every even position" is not LTL-definable.
    clk = gr1([], ['q', 'p'], g={'init': ['q'], 'inv': ['q <-> !X(q)', 'q -> p']})
    obs = gr1(['q', 'p'], ['o'], g={'inv': ['o <-> p']})
    got = gr1_to_contract(clk.compose(obs, vars_to_keep=['p']).to_dict())
    full = {'q', 'p', 'o'}
    joint = gr1_to_contract(clk.to_dict()).lan(R('1', {'q', 'p'}, full)).compose(
        gr1_to_contract(obs.to_dict()))
    hide = R('1', full, {'p', 'o'})
    exact = joint.lan(hide)
    print("    hidden clock: exact refines Pacti:", exact.refines(got),
          "| Pacti refines exact:", got.refines(exact))
    print("      unit, joint <= pb(hidden): exact", joint.refines(exact.pullback(hide)),
          "| Pacti", joint.refines(got.pullback(hide)))
    print("      for D = exact: joint <= pb(D) is", joint.refines(exact.pullback(hide)),
          "while Pacti's hidden contract <= D is", got.refines(exact))
    word = spot.product(got.beh, spot.complement(exact.beh)).accepting_word()
    print("      a behavior Pacti permits and the exact contract forbids:", word)


if __name__ == '__main__':
    main()
