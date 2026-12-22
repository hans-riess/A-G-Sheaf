# Temporal contract synchronization

A prototype of contract synchronization over shared abstractions, for contracts
over infinite traces. It adds two modules and changes no existing one.

- `agsheaf/temporal.py`: `TemporalContract` and `TemporalRelation`, saturated
  contracts whose legs are omega-regular languages held as
  [Spot](https://spot.lre.epita.fr) automata. The method names match
  `contracts.Contract`.
- `agsheaf/sync.py`: `SyncSheaf`, the synchronization bisheaf. Each oriented
  edge carries a link contract, and the flow `x <- x /\ Lx` computes the
  greatest synchronized cochain below the initial one. It runs on both the z3
  and the trace backend.
- `exp/temporal_sync.py`: the experiments below. `test/test_temporal.py` holds
  the checks.

Spot is not on PyPI. Install it with `conda install -c conda-forge spot`. The
tests are skipped without it, which is the case in CI.

## Why automata and not LTL formulas

Composition, quotient, meet, join and refinement stay inside LTL. Hiding does
not: hiding the clock `q` in `q & G(q <-> X !q) & G(q -> p)` leaves "p at every
even position", which no LTL formula defines. The Kan maps hide propositions,
so the legs are omega-regular languages. Existential hiding relabels the
automaton, and universal hiding is complement, hide, complement. Every
operation is exact, so `lan -| pullback`, `dual_pullback -| ran` and
`compose -| quotient` hold, and the tests confirm them on random LTL contracts
and relations.

A relation between alphabets is itself a trace language over both. The
relation `1` hides or cylindrifies, and an abstraction of fine propositions by
a coarse one is a relation such as `G(req <-> (qa | qb))`.

## Results of `python exp/temporal_sync.py`

The pipeline is planner P, tool T and summarizer S, linked by eventual-delivery
channels `(GF x, G(x -> F y))`. The tool distinguishes requests `qa` and `qb`,
and its interface with the planner sees only `req = qa | qb`.

1. **Eventual delivery.** The composite of the sender `(true, GF send)` and the
   channel, hidden by `lan`, equals `(true, GF recv)`. This is the row of the
   note that was derived by hand. Hidden by `ran` it is the inconsistent
   contract.
2. **Nominal run.** The flow stabilizes in two steps. The tool and the
   summarizer end with assumption `true` and guarantee `GF res` and `GF out`:
   each upstream guarantee discharges the next channel assumption. Initially
   the edge T -> S transmits the top contract, because universal hiding
   quantifies over the tool's undischarged private inputs. It carries content
   only after the first step. The limit also satisfies the equality form.
3. **Abstraction tolerance.** A private planner guarantee `G(call -> X !call)`
   leaves every interface synchronized and the limits at T and S unchanged. A
   tool that assumes `GF qa`, finer than the interface proposition, is not
   discharged: the coarse interface establishes only `GF(qa | qb)`.
4. **Faults.** A planner that guarantees only `F call` discharges no channel.
   No node collapses, both edges transmit top, and `undischarged()` reports
   them. In this run the assumption failure shows up on the edges and not as a
   top contract at a vertex. A summarizer that requires its input to stop
   (`FG !inp`) collapses to bottom, and only that vertex does.
5. **Link synthesis.** The quotient returns the canonical link
   `(GF send, GF send -> GF recv)` between `(true, GF send)` and a receiver
   contract, and the eventual-delivery channel refines it. Equality holds when
   the receiver's view mentions both propositions and fails when it mentions
   only `recv`, where the one-sided condition still holds.
6. **Pacti 0.4.0 GR(1).** On one-step delivery (`send -> X(recv)`, since
   `G(send -> F recv)` is not a GR(1) guarantee) Pacti's composite equals the
   exact hidden composite. On the hidden clock it returns `p` initially and
   nothing about later positions. That contract is sound (the exact one refines
   it) and strictly weaker, so it is not the value of the left adjoint: the
   joint contract refines the pullback of the exact contract, while Pacti's
   hidden contract does not refine the exact contract.

## Limits

- Automata are normalized to deterministic ones after each operation. Under
  Spot's nondeterministic `small` preference the repeated meets of the flow
  grew geometrically for a fixed language. Determinization is exponential in
  the worst case, and only examples with at most three propositions per
  alphabet have been run.
- Finite stabilization of the flow is observed here, not guaranteed. `converge`
  enforces a step budget.
- Propositions are Boolean. Pacti's GR(1) contracts also take integer and real
  variables, which this backend does not.
- The laws are checked on samples of 25 random LTL contracts each.
