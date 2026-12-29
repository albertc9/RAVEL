"""Build constant matrix products from shared pairs of signed digits.

Every output is a sum of terms `sign * (signal << shift)`. The canonical signed
digits of the coefficients are the first terms, with the inputs as signals. A
pair of terms that recurs, in any output and at any common shift and sign, is
formed once and becomes a signal itself.
"""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import heapq


@dataclass(frozen=True)
class SharedSums:
    """The nodes in evaluation order, as (id, operation, inputs, value)."""

    nodes: tuple[tuple[str, str, tuple[str, ...], int | None], ...]
    output_ids: tuple[str, ...]
    shared_uses: int


@dataclass
class _Signals:
    """Named values with the facts that decide which pair is worth sharing."""

    max_width: int
    names: list[str] = field(default_factory=list)
    widths: list[int] = field(default_factory=list)
    depths: list[int] = field(default_factory=list)
    nodes: list[tuple] = field(default_factory=list)
    shifts: dict[tuple[int, int], str] = field(default_factory=dict)

    def declare(self, name: str, width: int, depth: int) -> int:
        self.names.append(name)
        self.widths.append(min(width, self.max_width))
        self.depths.append(depth)
        return len(self.names) - 1

    def shifted(self, signal: int, amount: int) -> str:
        name = self.names[signal]
        if not amount:
            return name
        if (signal, amount) not in self.shifts:
            self.shifts[signal, amount] = f"{name}_shift{amount}"
            self.nodes.append((f"{name}_shift{amount}", "shift", (name,), amount))
        return self.shifts[signal, amount]

    def adder_bits(self, left: int, right: int, distance: int) -> int:
        """Bits of the adder for `left + (right << distance)`; the low bits of `left` pass through."""
        return max(1, max(self.widths[left], self.widths[right] + distance) + 1 - distance)

    def add(self, name: str, one: tuple, other: tuple, *, prefer_positive: bool = False) -> tuple:
        """Form the sum of two terms and return it as a term."""
        low, high = sorted((one, other), key=lambda term: term[1])
        if prefer_positive and low[2] < 0 < high[2]:
            low, high = high, low
        base = min(low[1], high[1])
        operands = self.shifted(low[0], low[1] - base), self.shifted(high[0], high[1] - base)
        self.nodes.append((name, "add" if low[2] == high[2] else "subtract", operands, None))
        width = 1 + max(self.widths[term[0]] + term[1] - base for term in (low, high))
        return self.declare(name, width, 1 + max(self.depths[low[0]], self.depths[high[0]])), base, low[2]


def share_digits(
    *,
    input_ids: Sequence[str],
    input_bits: int,
    outputs: Sequence[tuple[str, Mapping[int, int], int]],
    multiplied: frozenset[tuple[int, int]],
    modulus: int,
    digits: Callable[[int], Sequence[tuple[int, int]]],
) -> SharedSums:
    """Build every output, given as (name, coefficient by input index, constant).

    The (input index, coefficient) pairs in `multiplied` use a multiplier.
    """
    signals = _Signals(modulus.bit_length() - 1)
    for name in input_ids:
        signals.declare(name, input_bits, 0)
    products: dict[tuple[int, int], int] = {}
    rows: list[set[tuple[int, int, int]]] = []
    for _, coefficients, _ in outputs:
        terms = set()
        for index, coefficient in coefficients.items():
            if (index, coefficient) not in multiplied:
                terms |= {(index, shift, sign) for shift, sign in digits(coefficient)}
                continue
            if (index, coefficient) not in products:
                name = f"{input_ids[index]}_c{coefficient}_dsp"
                signals.nodes.append((name, "multiply", (input_ids[index],), coefficient))
                products[index, coefficient] = signals.declare(name, input_bits + coefficient.bit_length(), 1)
            terms.add((products[index, coefficient], 0, 1))
        rows.append(terms)

    shared_uses = _share_pairs(signals, rows)

    constants: dict[int, int] = {}
    results: dict[frozenset, str] = {}
    output_ids = []
    for (name, _, constant), terms in zip(outputs, rows):
        if constant or not terms:
            if constant not in constants:
                constant_name = f"constant{len(constants)}"
                signals.nodes.append((constant_name, "constant", (), constant))
                constants[constant] = signals.declare(constant_name, constant.bit_length() + 1, 0)
            terms = terms | {(constants[constant], 0, 1)}
        if frozenset(terms) not in results:
            results[frozenset(terms)] = _sum_terms(signals, name, terms)
        output_ids.append(results[frozenset(terms)])
    return SharedSums(tuple(signals.nodes), tuple(output_ids), shared_uses)


def _share_pairs(signals: _Signals, rows: list[set[tuple[int, int, int]]]) -> int:
    """Replace recurring pairs in place, the largest saving first, and count the uses saved."""

    def pattern(one, other):
        low, high = sorted((one, other), key=lambda term: (term[1], term[0], term[2]))
        return low[0], high[0], high[1] - low[1], low[2] * high[2]

    counts: Counter = Counter()

    def entry(key):
        left, right, distance, _ = key
        saving = (counts[key] - 1) * signals.adder_bits(left, right, distance)
        return -saving, max(signals.depths[left], signals.depths[right]), key

    for terms in rows:
        ordered = sorted(terms)
        counts.update(pattern(one, other) for position, one in enumerate(ordered) for other in ordered[position + 1:])
    queue = [entry(key) for key, uses in counts.items() if uses > 1]
    heapq.heapify(queue)

    def insert(terms, term):
        for other in terms:
            key = pattern(term, other)
            counts[key] += 1
            if counts[key] > 1:
                heapq.heappush(queue, entry(key))
        terms.add(term)

    def remove(terms, term):
        terms.discard(term)
        counts.subtract(pattern(term, other) for other in terms)

    shared_uses = 0
    while queue:
        candidate = heapq.heappop(queue)
        key = candidate[2]
        if counts[key] < 2:
            continue
        if candidate != entry(key):
            heapq.heappush(queue, entry(key))
            continue
        left, right, distance, relation = key
        found = []
        for terms in rows:
            for term in sorted(term for term in terms if term[0] == left):
                other = right, term[1] + distance, term[2] * relation
                # A term already used by an overlapping occurrence is gone.
                if term in terms and other in terms:
                    remove(terms, term)
                    remove(terms, other)
                    found.append((terms, term, other))
        if len(found) < 2:
            # The count included overlapping occurrences; one is left, so nothing is shared.
            for terms, term, other in found:
                insert(terms, term)
                insert(terms, other)
            counts[key] = 0
            continue
        # Outputs that are this pair alone need its sign. Larger sums absorb either sign.
        needed = -1 if all(not terms and term[2] < 0 for terms, term, _ in found) else 1
        index, _, sign = signals.add(f"shared{len(signals.names)}", (left, 0, needed), (right, distance, relation * needed),
                                     prefer_positive=needed < 0)
        shared_uses += len(found) - 1
        for terms, term, _ in found:
            insert(terms, (index, term[1], term[2] * sign * needed))
    return shared_uses


def _sum_terms(signals: _Signals, name: str, terms: set[tuple[int, int, int]]) -> str:
    """Add the terms of one output, the shallowest first, and return the node of the result."""

    def entry(term):
        return signals.depths[term[0]], term[1], signals.widths[term[0]], term

    queue = [entry(term) for term in terms]
    heapq.heapify(queue)
    ordinal = 0
    while len(queue) > 1:
        one, other = heapq.heappop(queue)[-1], heapq.heappop(queue)[-1]
        heapq.heappush(queue, entry(signals.add(f"{name}_sum{ordinal}", one, other, prefer_positive=not queue)))
        ordinal += 1
    signal, shift, sign = queue[0][-1]
    result = signals.shifted(signal, shift)
    if sign < 0:
        signals.nodes.append((f"{name}_negate", "negate", (result,), None))
        result = f"{name}_negate"
    return result
