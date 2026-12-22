"""
Assume-guarantee contracts over infinite traces.

`contracts.Contract` takes its behaviors to be valuations of z3 variables. Here
a behavior is an infinite trace over a set of atomic propositions, and the two
legs of a contract are omega-regular languages held as Spot automata. The
contract algebra is the same set algebra in both cases: a saturated contract is
a pair (E, M) of sets of behaviors with the complement of E inside M, where E
holds the admitted environments and M the permitted behaviors (A => G).

Omega-regular languages are used instead of LTL formulas because the Kan maps
hide propositions, and LTL is not closed under hiding. Every operation below is
exact: Boolean operations are automaton products and complements, existential
hiding is a relabeling, and universal hiding is complement, hide, complement.

`TemporalContract` and `TemporalRelation` mirror the method names of `Contract`
and `Relation`, so code written against one (for example `sync.SyncSheaf`) runs
on the other.

Spot (https://spot.lre.epita.fr) is not on PyPI. Install it with
`conda install -c conda-forge spot`.
"""
from typing import Iterable, Optional, Union

try:
    import spot
except ImportError as exc:  # pragma: no cover - exercised only without Spot
    raise ImportError(
        "agsheaf.temporal needs Spot's Python bindings, which are not on PyPI; "
        "install them with `conda install -c conda-forge spot`"
    ) from exc

Language = Union[str, "spot.formula", "spot.twa_graph"]


# ----------------------------------------------------------------------
# omega-regular languages
# ----------------------------------------------------------------------

def lang(x: Language) -> "spot.twa_graph":
    """An automaton for `x`, which is an LTL string, a Spot formula or an automaton."""
    if isinstance(x, spot.twa_graph):
        return x
    return spot.translate(x if isinstance(x, spot.formula) else spot.formula(x))


def _small(aut: "spot.twa_graph") -> "spot.twa_graph":
    """
    Normalizes an automaton to a deterministic one with a generic acceptance
    condition. The flow meets a contract with itself repeatedly, and under the
    nondeterministic 'small' preference those products were measured to grow
    geometrically (2, 8, 32 states) for a fixed language. Determinization is
    exponential in the worst case.
    """
    return aut.postprocess('generic', 'deterministic', 'high')


def l_and(a, b):
    return _small(spot.product(a, b))


def l_or(a, b):
    return _small(spot.product_or(a, b))


def l_not(a):
    return _small(spot.complement(a))


def l_exists(a, aps: Iterable[str]):
    """Existential hiding: the traces that extend, over `aps`, to a trace of `a`."""
    aps = [p for p in aps if any(str(q) == p for q in a.ap())]
    if not aps:
        return a
    rm = spot.remove_ap()
    for p in aps:
        rm.add_ap(p)
    return _small(rm.strip(a))


def l_forall(a, aps: Iterable[str]):
    """Universal hiding: the traces whose every extension over `aps` lies in `a`."""
    aps = [p for p in aps if any(str(q) == p for q in a.ap())]
    if not aps:
        return a
    return l_not(l_exists(l_not(a), aps))


def l_subset(a, b) -> bool:
    """Language inclusion, L(a) inside L(b)."""
    return bool(spot.contains(b, a))


def l_equal(a, b) -> bool:
    return bool(spot.are_equivalent(a, b))


TRUE = lang('1')
FALSE = lang('0')


# ----------------------------------------------------------------------
# relations and contracts
# ----------------------------------------------------------------------

class TemporalRelation:
    """
    A relation between the traces over `source_aps` and the traces over
    `target_aps`, given as an omega-regular language over the union.

    As in `contracts.Relation`, a proposition in both alphabets is a coordinate
    the two sides share, and the Kan maps leave it free. Consequently the
    relation `1` between an alphabet and a larger one is cylindrification, and
    between an alphabet and a smaller one it is the projection that hides the
    difference. An abstraction of the fine propositions a, b by a coarse
    proposition c is a relation such as `G(c <-> (a | b))`.
    """
    def __init__(self, rel: Language, source_aps: Iterable[str], target_aps: Iterable[str]):
        self.rel = lang(rel)
        self.source_aps = frozenset(source_aps)
        self.target_aps = frozenset(target_aps)
        stray = {str(p) for p in self.rel.ap()} - self.source_aps - self.target_aps
        if stray:
            raise ValueError(f"relation mentions propositions outside both alphabets: {sorted(stray)}")

    def __repr__(self):
        return f"TemporalRelation({sorted(self.source_aps)} -> {sorted(self.target_aps)})"


class TemporalContract:
    """
    A saturated assume-guarantee contract (E, M) over infinite traces.

    Build one from an assumption and a guarantee with `TemporalContract(a, g, aps)`;
    the stored behavior leg is the saturation `!a | g`. `from_legs` takes the
    pair (E, M) directly.
    """
    def __init__(self, a: Language, g: Language, aps: Iterable[str]):
        self.aps = frozenset(aps)
        self.env = lang(a)
        self.beh = l_or(l_not(self.env), lang(g))
        self._check()

    @classmethod
    def from_legs(cls, env, beh, aps: Iterable[str]) -> 'TemporalContract':
        c = cls.__new__(cls)
        c.aps = frozenset(aps)
        c.env, c.beh = env, beh
        c._check()
        return c

    def _check(self):
        for leg in (self.env, self.beh):
            stray = {str(p) for p in leg.ap()} - self.aps
            if stray:
                raise ValueError(f"contract mentions propositions outside its alphabet: {sorted(stray)}")

    def _same_alphabet(self, other: 'TemporalContract'):
        if self.aps != other.aps:
            raise ValueError(f"alphabet mismatch: {sorted(self.aps)} vs {sorted(other.aps)}")
        return self.aps

    # -- lattice ---------------------------------------------------------

    def top_like(self) -> 'TemporalContract':
        """The incompatible contract over this alphabet: no environment is admitted."""
        return TemporalContract.from_legs(FALSE, TRUE, self.aps)

    def bot_like(self) -> 'TemporalContract':
        """The inconsistent contract over this alphabet: no behavior is permitted."""
        return TemporalContract.from_legs(TRUE, FALSE, self.aps)

    def refines(self, other: 'TemporalContract') -> bool:
        """self <= other: self admits more environments and permits fewer behaviors."""
        self._same_alphabet(other)
        return l_subset(other.env, self.env) and l_subset(self.beh, other.beh)

    def __eq__(self, other) -> bool:
        if not isinstance(other, TemporalContract):
            return NotImplemented
        return (self.aps == other.aps and l_equal(self.env, other.env)
                and l_equal(self.beh, other.beh))

    __hash__ = None

    def is_consistent(self) -> bool:
        return not self.beh.is_empty()

    def is_compatible(self) -> bool:
        return not self.env.is_empty()

    def meet(self, other: 'TemporalContract') -> 'TemporalContract':
        vs = self._same_alphabet(other)
        return TemporalContract.from_legs(l_or(self.env, other.env),
                                          l_and(self.beh, other.beh), vs)

    def join(self, other: 'TemporalContract') -> 'TemporalContract':
        vs = self._same_alphabet(other)
        return TemporalContract.from_legs(l_and(self.env, other.env),
                                          l_or(self.beh, other.beh), vs)

    # -- quantale --------------------------------------------------------

    def compose(self, other: 'TemporalContract') -> 'TemporalContract':
        """C || C' = ((E & E') | !(M & M'), M & M'), as in `Contract.compose`."""
        vs = self._same_alphabet(other)
        joint = l_and(self.beh, other.beh)
        return TemporalContract.from_legs(
            l_or(l_and(self.env, other.env), l_not(joint)), joint, vs)

    def quotient(self, other: 'TemporalContract') -> 'TemporalContract':
        """C / C' = (E & M', (M & E') | !(E & M')), the residual of composition."""
        vs = self._same_alphabet(other)
        env = l_and(self.env, other.beh)
        return TemporalContract.from_legs(
            env, l_or(l_and(self.beh, other.env), l_not(env)), vs)

    # -- Kan maps --------------------------------------------------------

    def _along(self, relation: TemporalRelation, backward: bool, universal_env: bool):
        src, tgt = relation.source_aps, relation.target_aps
        here, there = (tgt, src) if backward else (src, tgt)
        if self.aps != here:
            raise ValueError(f"contract over {sorted(self.aps)} does not live on "
                             f"{sorted(here)}")
        hidden = here - there
        r = relation.rel

        def forall(leg):
            return l_forall(l_or(l_not(r), leg), hidden)

        def exists(leg):
            return l_exists(l_and(r, leg), hidden)

        if universal_env:
            return TemporalContract.from_legs(forall(self.env), exists(self.beh), there)
        return TemporalContract.from_legs(exists(self.env), forall(self.beh), there)

    def lan(self, relation: TemporalRelation) -> 'TemporalContract':
        """(forall E, exists M) along R. Left adjoint to `pullback`."""
        return self._along(relation, backward=False, universal_env=True)

    def ran(self, relation: TemporalRelation) -> 'TemporalContract':
        """(exists E, forall M) along R. Right adjoint to `dual_pullback`."""
        return self._along(relation, backward=False, universal_env=False)

    def pullback(self, relation: TemporalRelation) -> 'TemporalContract':
        """(exists E, forall M) along the opposite of R. Right adjoint to `lan`."""
        return self._along(relation, backward=True, universal_env=False)

    def dual_pullback(self, relation: TemporalRelation) -> 'TemporalContract':
        """(forall E, exists M) along the opposite of R. Left adjoint to `ran`."""
        return self._along(relation, backward=True, universal_env=True)

    # -- display ---------------------------------------------------------

    def describe(self, candidates: Optional[Iterable[str]] = None) -> str:
        """
        A readable form of the two legs. Each leg is matched against the LTL
        formulas in `candidates`; a leg that matches none is reported by the
        size of its automaton.
        """
        def name(leg):
            for f in ['1', '0', *(candidates or [])]:
                if {str(p) for p in spot.atomic_prop_collect(spot.formula(f))} <= self.aps and l_equal(leg, lang(f)):
                    return f
            return f"<automaton, {leg.num_states()} states>"
        return f"(E: {name(self.env)}, M: {name(self.beh)})"

    def __repr__(self):
        return f"TemporalContract{self.describe()} over {sorted(self.aps)}"
