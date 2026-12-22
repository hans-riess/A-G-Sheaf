"""
Contract synchronization over shared abstractions.

In a `ContractSheaf` the two endpoints of an interface must push to the same
contract on the edge. Here each oriented edge e : v -> w also carries a link
contract tau_e, the contract of the component (a channel, an adapter) that
carries data from v to w, and the condition on e is

    lan_w(x_w) = lan_v(x_v) || tau_e            (mode "equal")
    lan_w(x_w) <= lan_v(x_v) || tau_e           (mode "downstream")

Composition discharges the assumption of the link wherever the guarantee of v
establishes it, so assumptions take part in the flow. The restrictions

    F_{v<e} = (- || tau_e) . lan_v        F_{w<e} = lan_w

are left adjoints for every relation, with right adjoints pb_v . (- / tau_e) and
pb_w, and the Laplacian

    (Lx)_u = /\_{e : t -> u} pb_u(lan_t(x_t) || tau_e)
             /\ /\_{e : u -> t} pb_u(lan_t(x_t) / tau_e)

has the synchronized cochains as its suffix points (x <= Lx). The second family
of terms is dropped in mode "downstream".

A link that mentions private variables of v lives on a larger alphabet. Pass
`hide`, the relation from the alphabet of the link to the edge alphabet, and
the source restriction becomes lan_hide(lan_v(x_v) || tau_e).

The class is written against the method names shared by `contracts.Contract`
(z3 predicates) and `temporal.TemporalContract` (omega-regular trace languages),
and runs on both.
"""
from typing import Any, Dict, List, Mapping, Optional, Tuple

import networkx as nx

EQUAL = "equal"
DOWNSTREAM = "downstream"


def _top(c):
    """The top contract over the alphabet of `c`, for either backend."""
    if hasattr(c, "top_like"):
        return c.top_like()
    from .contracts import top
    return top(c.vars)


class NotStabilized(RuntimeError):
    """The flow did not reach a fixed point within the step budget."""


class SyncSheaf(nx.DiGraph):
    """
    A synchronization bisheaf of contract lattices over an oriented graph.

    Each node carries its contract under the attribute ``c``. Each oriented
    edge (v, w) carries the link ``link``, the relations ``rel_src`` and
    ``rel_tgt`` out of the node alphabets, and optionally ``hide``.
    """

    def add_link(self, v: Any, w: Any, link, rel_src, rel_tgt, hide=None) -> None:
        """
        Adds the oriented edge v -> w.

        Without `hide`, `rel_src` and `rel_tgt` relate the alphabets of v and w
        to the edge alphabet, on which `link` lives. With `hide`, `rel_src`
        relates the alphabet of v to the alphabet of `link`, and `hide` relates
        the alphabet of `link` to the edge alphabet.
        """
        self.add_edge(v, w, link=link, rel_src=rel_src, rel_tgt=rel_tgt, hide=hide)

    def contract(self, i: Any):
        return self.nodes[i]['c']

    def assignment(self) -> Dict[Any, Any]:
        return {i: self.contract(i) for i in self.nodes()}

    # -- restrictions and their right adjoints ---------------------------

    def source_view(self, v: Any, w: Any, c):
        """F_{v<e}(c): the contract of v, composed with the link, on the edge."""
        e = self.edges[v, w]
        out = c.lan(e['rel_src']).compose(e['link'])
        return out if e['hide'] is None else out.lan(e['hide'])

    def target_view(self, v: Any, w: Any, c):
        """F_{w<e}(c): the contract of w on the edge."""
        return c.lan(self.edges[v, w]['rel_tgt'])

    def source_coextension(self, v: Any, w: Any, z):
        """The right adjoint of `source_view`, from the edge to v."""
        e = self.edges[v, w]
        if e['hide'] is not None:
            z = z.pullback(e['hide'])
        return z.quotient(e['link']).pullback(e['rel_src'])

    def target_coextension(self, v: Any, w: Any, z):
        """The right adjoint of `target_view`, from the edge to w."""
        return z.pullback(self.edges[v, w]['rel_tgt'])

    # -- synchronization -------------------------------------------------

    def is_synchronized_on(self, v: Any, w: Any, x: Optional[Mapping] = None,
                           mode: str = DOWNSTREAM) -> bool:
        x = self.assignment() if x is None else x
        tgt = self.target_view(v, w, x[w])
        src = self.source_view(v, w, x[v])
        if mode == DOWNSTREAM:
            return tgt.refines(src)
        if mode != EQUAL:
            raise ValueError(f"mode must be {EQUAL!r} or {DOWNSTREAM!r}, got {mode!r}")
        return tgt == src

    def is_synchronized(self, x: Optional[Mapping] = None, mode: str = DOWNSTREAM) -> bool:
        return all(self.is_synchronized_on(v, w, x, mode) for v, w in self.edges())

    def laplacian(self, x: Optional[Mapping] = None, mode: str = DOWNSTREAM) -> Dict[Any, Any]:
        """(Lx)_u for every node, computed from the frozen assignment `x`."""
        if mode not in (EQUAL, DOWNSTREAM):
            raise ValueError(f"mode must be {EQUAL!r} or {DOWNSTREAM!r}, got {mode!r}")
        x = self.assignment() if x is None else x
        out = {}
        for u in self.nodes():
            acc = _top(x[u])
            for t in self.predecessors(u):
                acc = acc.meet(self.target_coextension(
                    t, u, self.source_view(t, u, x[t])))
            if mode == EQUAL:
                for t in self.successors(u):
                    acc = acc.meet(self.source_coextension(
                        u, t, self.target_view(u, t, x[t])))
            out[u] = acc
        return out

    def is_suffix(self, x: Optional[Mapping] = None, mode: str = DOWNSTREAM) -> bool:
        """x <= Lx. These are the synchronized cochains."""
        x = self.assignment() if x is None else x
        lx = self.laplacian(x, mode)
        return all(x[u].refines(lx[u]) for u in self.nodes())

    def converge(self, mode: str = DOWNSTREAM, max_steps: int = 50) -> int:
        """
        Runs the harmonic flow x <- x /\\ Lx in place until it stabilizes and
        returns the number of steps that changed the assignment. The limit is
        the greatest synchronized cochain below the initial assignment.

        Over an infinite behavior set the flow need not stabilize in finitely
        many steps, so the budget is enforced and `NotStabilized` is raised.
        """
        for step in range(max_steps):
            x = self.assignment()
            lx = self.laplacian(x, mode)
            changed = False
            for u in self.nodes():
                new = x[u].meet(lx[u])
                if not x[u].refines(new):
                    changed = True
                    self.nodes[u]['c'] = new
            if not changed:
                return step
        raise NotStabilized(f"no fixed point within {max_steps} steps")

    # -- diagnostics -----------------------------------------------------

    def collapsed(self) -> Dict[Any, str]:
        """Nodes whose contract is inconsistent (bottom) or incompatible (top)."""
        out = {}
        for i in self.nodes():
            c = self.contract(i)
            if not c.is_consistent():
                out[i] = 'inconsistent'
            elif not c.is_compatible():
                out[i] = 'incompatible'
        return out

    def undischarged(self, x: Optional[Mapping] = None) -> List[Tuple[Any, Any]]:
        """
        The edges whose source view admits no environment. On such an edge the
        guarantee of the source does not establish the assumption of the link,
        and the edge transmits the top contract, which teaches the target nothing.
        """
        x = self.assignment() if x is None else x
        return [(v, w) for v, w in self.edges()
                if not self.source_view(v, w, x[v]).is_compatible()]

    # -- link synthesis --------------------------------------------------

    def synthesize_link(self, v: Any, w: Any, x: Optional[Mapping] = None):
        """
        The canonical link lan_w(x_w) / lan_v(x_v) on the edge alphabet, and
        whether it synchronizes the edge with equality. It is the largest link
        tau with lan_v(x_v) || tau <= lan_w(x_w), and some link achieves
        equality if and only if this one does.
        """
        e = self.edges[v, w]
        if e['hide'] is not None:
            raise ValueError("link synthesis is defined for links on the edge alphabet")
        x = self.assignment() if x is None else x
        src = x[v].lan(e['rel_src'])
        tgt = x[w].lan(e['rel_tgt'])
        link = tgt.quotient(src)
        return link, src.compose(link) == tgt
