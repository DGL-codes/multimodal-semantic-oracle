"""Bounded fixed-point arithmetic shared by the witness builder and Circom 0.5.

Every division constrains its quotient and remainder. Comparisons are range
checked, so an unconstrained Python hint cannot stand in for an arithmetic rule.
"""
from __future__ import annotations

from dataclasses import dataclass
from bisect import bisect_right
from functools import lru_cache
import hashlib
from math import isqrt


SCALE = 10 ** 12
BITS = 80
FIELD = 21888242871839275222246405745257275088548364400416034343698204186575808495617


@lru_cache(maxsize=1)
def _decimal_intervals():
    r"""Partition Unicode exactly as Python's regular-expression ``\d`` does."""
    intervals = []
    start, decimal = 0, False
    for codepoint in range(0x110000):
        current = chr(codepoint).isdecimal()
        if current != decimal:
            intervals.append((start, codepoint - 1, int(decimal)))
            start, decimal = codepoint, current
    intervals.append((start, 0x10FFFF, int(decimal)))
    return tuple(intervals)


@lru_cache(maxsize=1)
def _unicode_digit_template():
    intervals = _decimal_intervals()
    encoded = [low + (high << 21) + (flag << 42) for low, high, flag in intervals]
    count = len(intervals)
    return f"""
template UnicodeDigit() {{
    signal input codepoint;
    signal input is_digit;
    signal input digit;
    signal input lower;
    signal input upper;
    signal input tens;
    signal encoded;
    signal member[{count + 1}];
    component lowBits = Bits(21);
    component highBits = Bits(21);
    component tensBits = Bits(3);
    component digitBits = Bits(4);
    lowBits.in <== lower;
    highBits.in <== upper;
    tensBits.in <== tens;
    digitBits.in <== digit;
    is_digit * (is_digit - 1) === 0;
    encoded <== lower + upper * {1 << 21} + is_digit * {1 << 42};
    member[0] <== 1;
    var intervals[{count}] = {encoded};
    for (var i = 0; i < {count}; i++) {{
        member[i + 1] <== member[i] * (encoded - intervals[i]);
    }}
    member[{count}] === 0;
    component belowLow = LT(21);
    component aboveHigh = LT(21);
    component validDigit = LT(4);
    belowLow.a <== codepoint;
    belowLow.b <== lower;
    belowLow.out === 0;
    aboveHigh.a <== upper;
    aboveHigh.b <== codepoint;
    aboveHigh.out === 0;
    validDigit.a <== digit;
    validDigit.b <== 10;
    validDigit.out === 1;
    10 * tens + digit === is_digit * (codepoint - lower);
}}
"""

HELPERS = r"""
template Bits(n) {
    signal input in;
    signal output out[n];
    var total = 0;
    for (var i = 0; i < n; i++) {
        out[i] <-- (in >> i) & 1;
        out[i] * (out[i] - 1) === 0;
        total += out[i] * (2 ** i);
    }
    total === in;
}
template Zero() {
    signal input in;
    signal output out;
    signal inverse;
    inverse <-- in != 0 ? 1 / in : 0;
    out <== 1 - in * inverse;
    in * out === 0;
}
template LT(n) {
    signal input a;
    signal input b;
    signal output out;
    component bits = Bits(n + 1);
    bits.in <== a + (2 ** n) - b;
    out <== 1 - bits.out[n];
}
"""


@dataclass(frozen=True)
class Wire:
    ref: str
    value: int


class Circuit:
    def __init__(self):
        self.lines = []
        self.witness = []
        self.claimed = []
        self._counter = 0
        self._ranges = set()
        self._components = {}
        self._templates = {}

    def constant(self, value):
        return Wire(str(int(value)), int(value))

    def fixed(self, value):
        return self.constant(round(float(value) * SCALE))

    def component(self, prefix, template):
        count = self._components.get(prefix, 0)
        self._components[prefix] = count + 1
        name = f"{prefix}[{count}]"
        self.lines.append(f"{name} = {template};")
        return name

    def private(self, value, *, bits=BITS, signed=True):
        wire = Wire(f"witness[{len(self.witness)}]", int(value))
        self.witness.append(int(value))
        self.range(wire, bits=bits, signed=signed)
        return wire

    def range(self, wire, *, bits=BITS, signed=True):
        key = (wire.ref, bits, signed)
        if key in self._ranges:
            return
        offset = 2 ** (bits - 1) if signed else 0
        if not 0 <= wire.value + offset < 2 ** bits:
            raise ValueError(f"fixed-point value exceeds the {bits}-bit circuit domain")
        name = self.component(f"range{bits}", f"Bits({bits})")
        self.lines.append(f"{name}.in <== {wire.ref} + {offset};")
        self._ranges.add(key)

    def assign(self, expression, value):
        name = f"v[{self._counter}]"
        self._counter += 1
        self.lines.append(f"{name} <== {expression};")
        return Wire(name, int(value))

    def subcircuit(self, template, inputs, build):
        """Keep repeated parsing blocks in separate WASM functions."""
        child = Circuit()
        outputs = build(child, [Wire(f"inputs[{i}]", wire.value) for i, wire in enumerate(inputs)])
        definition = "\n".join([
            f"template {template}() {{",
            f"signal input inputs[{len(inputs)}];",
            f"signal input witness[{len(child.witness)}];",
            f"signal output out[{len(outputs)}];",
            f"signal v[{child._counter}];",
            *(f"component {name}[{count}];" for name, count in child._components.items()),
            *child.lines,
            *(f"out[{i}] <== {wire.ref};" for i, wire in enumerate(outputs)),
            "}",
        ])
        self._templates.update(child._templates)
        if template in self._templates and self._templates[template] != definition:
            raise ValueError("subcircuit shape must be independent of private witness values")
        self._templates[template] = definition
        component = self.component(template, f"{template}()")
        self.lines.extend(f"{component}.inputs[{i}] <== {wire.ref};" for i, wire in enumerate(inputs))
        for i, value in enumerate(child.witness):
            self.lines.append(f"{component}.witness[{i}] <== witness[{len(self.witness)}];")
            self.witness.append(value)
        return [Wire(f"{component}.out[{i}]", wire.value) for i, wire in enumerate(outputs)]

    def add(self, *values):
        if not values:
            return self.constant(0)
        return self.assign(" + ".join(f"({v.ref})" for v in values), sum(v.value for v in values))

    def sub(self, a, b):
        return self.assign(f"{a.ref} - ({b.ref})", a.value - b.value)

    def product(self, a, b):
        return self.assign(f"{a.ref} * ({b.ref})", a.value * b.value)

    def lt(self, a, b):
        self.range(a)
        self.range(b)
        name = self.component("lt", f"LT({BITS})")
        offset = 2 ** (BITS - 1)
        self.lines.extend([
            f"{name}.a <== {a.ref} + {offset};",
            f"{name}.b <== {b.ref} + {offset};",
        ])
        return Wire(f"{name}.out", int(a.value < b.value))

    def eq(self, a, b):
        name = self.component("eq", "Zero()")
        self.lines.append(f"{name}.in <== {a.ref} - ({b.ref});")
        return Wire(f"{name}.out", int(a.value == b.value))

    def choose(self, flag, yes, no):
        delta = self.product(flag, self.sub(yes, no))
        return self.add(no, delta)

    def minimum(self, a, b):
        return self.choose(self.lt(a, b), a, b)

    def maximum(self, a, b):
        return self.choose(self.lt(a, b), b, a)

    def absolute(self, value):
        return self.choose(self.lt(value, self.constant(0)), self.sub(self.constant(0), value), value)

    def quotient(self, numerator, denominator):
        if denominator.value <= 0:
            raise ValueError("circuit division requires a positive denominator")
        bits = max(1, denominator.value.bit_length()) if denominator.ref.isdecimal() else BITS
        self.range(denominator, bits=bits, signed=False)
        q_value, r_value = divmod(numerator.value, denominator.value)
        quotient = self.private(q_value)
        remainder = self.private(r_value, bits=bits, signed=False)
        self.lines.append(f"{quotient.ref} * {denominator.ref} === {numerator.ref} - {remainder.ref};")
        below = self.component(f"unsignedLt{bits}", f"LT({bits})")
        self.lines.extend([f"{below}.a <== {remainder.ref};", f"{below}.b <== {denominator.ref};", f"{below}.out === 1;"])
        return quotient

    def multiply(self, a, b):
        return self.quotient(self.product(a, b), self.constant(SCALE))

    def divide(self, a, b):
        return self.quotient(self.product(a, self.constant(SCALE)), b)

    def root(self, value):
        self.range(value, signed=False)
        radicand = self.product(value, self.constant(SCALE))
        result = self.private(isqrt(radicand.value), signed=False)
        remainder = self.sub(radicand, self.product(result, result))
        self.range(remainder, signed=False)
        bound = self.add(self.product(self.constant(2), result), self.constant(1))
        below = self.lt(remainder, bound)
        self.lines.append(f"{below.ref} === 1;")
        return result

    def dot(self, left, right):
        products = [self.product(a, b) for a, b in zip(left, right)]
        return self.quotient(self.add(*products), self.constant(SCALE))

    def field_hash(self, values):
        # MiMC-7 sponge, 91 rounds. Bind public query/schema metadata and outputs.
        state = self.constant(0)
        for value in values:
            state = self.add(state, value)
            for round_index in range(91):
                constant = int.from_bytes(hashlib.sha256(f"LASO-MiMC7-{round_index}".encode()).digest(), "big") % FIELD
                x = self.add(state, self.constant(constant))
                x2 = self.assign(f"{x.ref} * {x.ref}", x.value ** 2 % FIELD)
                x4 = self.assign(f"{x2.ref} * {x2.ref}", x2.value ** 2 % FIELD)
                x6 = self.assign(f"{x4.ref} * {x2.ref}", x4.value * x2.value % FIELD)
                state = self.assign(f"{x6.ref} * {x.ref}", x6.value * x.value % FIELD)
        return state

    def constrain_text_numbers(self, chunks, text_length, numbers, number_count):
        r"""Constrain ordered ``-?\d+(?:\.\d+)?`` extraction from private UTF-8.

        A streaming parser consumes every report byte, including across chunk
        boundaries. Unicode classification uses a constrained interval lookup.
        Decimal values use SCALE precision with nearest-even rounding, including
        guard/sticky digits. Neither token boundaries nor values are trusted hints.
        """
        c = self
        zero, one = c.constant(0), c.constant(1)
        intervals = _decimal_intervals()
        starts = [lower for lower, _, _ in intervals]

        def below(a, b, bits):
            c.range(a, bits=bits, signed=False)
            c.range(b, bits=bits, signed=False)
            component = c.component(f"textLt{bits}", f"LT({bits})")
            c.lines.extend([f"{component}.a <== {a.ref};", f"{component}.b <== {b.ref};"])
            return Wire(f"{component}.out", int(a.value < b.value))

        def require_zero(value):
            c.lines.append(f"{value.ref} === 0;")

        def classify(codepoint):
            lower, upper, decimal = intervals[bisect_right(starts, codepoint.value) - 1]
            offset = codepoint.value - lower if decimal else 0
            c._templates["UnicodeDigit"] = _unicode_digit_template()
            component = c.component("textDigit", "UnicodeDigit()")
            c.lines.append(f"{component}.codepoint <== {codepoint.ref};")
            # These hints remain private. The child circuit constrains interval
            # membership, bounds, category and digit value independently.
            inputs = {"lower": lower, "upper": upper, "is_digit": decimal,
                      "tens": offset // 10, "digit": offset % 10}
            wires = {}
            for name, value in inputs.items():
                wire = Wire(f"witness[{len(c.witness)}]", value)
                c.witness.append(value)
                c.lines.append(f"{component}.{name} <== {wire.ref};")
                wires[name] = wire
            return wires["is_digit"], wires["digit"]

        # State 0 is outside a token, 1 is an integer, 2 a fraction, and 3 a
        # pending decimal point. A dot belongs to a token only if digits follow.
        state, previous_minus, negative = zero, zero, zero
        magnitude, guard, sticky = zero, zero, zero
        factor = c.constant(SCALE)
        count = zero
        outputs = [zero for _ in numbers]

        def consume(codepoint, event, is_digit, digit):
            nonlocal state, previous_minus, negative, magnitude, guard, sticky, factor, count, outputs
            integer = c.eq(state, one)
            fractional = c.eq(state, c.constant(2))
            pending = c.eq(state, c.constant(3))
            active = c.add(integer, fractional, pending)
            fraction_digit = c.product(is_digit, c.add(fractional, pending))
            starts_number = c.product(is_digit, c.sub(one, active))
            hold_dot = c.product(c.product(c.sub(one, is_digit), integer),
                                    c.eq(codepoint, c.constant(46)))
            finishes = c.product(event, c.product(c.sub(one, is_digit), c.sub(active, hold_dot)))

            half = c.private(magnitude.value // 2, bits=80, signed=False)
            odd = c.private(magnitude.value % 2, bits=1, signed=False)
            require_zero(c.sub(magnitude, c.add(c.product(half, c.constant(2)), odd)))
            tie_up = c.product(c.eq(guard, c.constant(5)),
                                  c.sub(one, c.eq(c.add(sticky, odd), zero)))
            round_up = c.add(below(c.constant(5), guard, 4), tie_up)
            rounded = c.add(magnitude, round_up)
            signed = c.choose(negative, c.sub(zero, rounded), rounded)
            outputs = [c.add(value, c.product(signed, c.product(finishes, c.eq(count, c.constant(k)))))
                       for k, value in enumerate(outputs)]
            count = c.add(count, finishes)

            next_factor = c.private(factor.value // 10, bits=40, signed=False)
            remainder = c.private(factor.value % 10, bits=4, signed=False)
            require_zero(c.sub(factor, c.add(c.product(next_factor, c.constant(10)), remainder)))
            c.lines.append(f"{below(remainder, c.constant(10), 4).ref} === 1;")
            integer_value = c.add(c.product(c.choose(integer, magnitude, zero), c.constant(10)),
                                     c.product(digit, c.constant(SCALE)))
            fractional_value = c.add(magnitude, c.product(digit, next_factor))
            next_magnitude = c.choose(is_digit, c.choose(fraction_digit, fractional_value, integer_value),
                                         c.choose(hold_dot, magnitude, zero))
            magnitude = c.choose(event, next_magnitude, magnitude)
            c.range(magnitude, bits=80, signed=False)
            next_guard = c.choose(c.eq(factor, one), digit, guard)
            guard = c.choose(event, c.choose(starts_number, zero,
                                c.choose(fraction_digit, next_guard, guard)), guard)
            extra_nonzero = c.product(c.eq(factor, zero), c.sub(one, c.eq(digit, zero)))
            next_sticky = c.sub(one, c.eq(c.add(sticky, extra_nonzero), zero))
            sticky = c.choose(event, c.choose(starts_number, zero,
                                 c.choose(fraction_digit, next_sticky, sticky)), sticky)
            factor = c.choose(c.product(event, fraction_digit), next_factor,
                                 c.choose(c.product(event, starts_number), c.constant(SCALE), factor))
            negative = c.choose(c.product(event, starts_number), previous_minus, negative)
            next_state = c.choose(is_digit, c.choose(c.add(fractional, pending), c.constant(2), one),
                                     c.product(hold_dot, c.constant(3)))
            state = c.choose(event, next_state, state)
            previous_minus = c.choose(event, c.eq(codepoint, c.constant(45)), previous_minus)

        remaining, accumulator, minimum = zero, zero, zero

        def process_chunk(child, inputs):
            nonlocal c, state, previous_minus, negative, magnitude, guard, sticky, factor, count, outputs
            nonlocal remaining, accumulator, minimum
            c = child
            (chunk, length, offset, state, previous_minus, negative, magnitude,
             guard, sticky, factor, count, remaining, accumulator, minimum, *outputs) = inputs
            bits = c.component("textChunkBits", "Bits(240)")
            c.lines.append(f"{bits}.in <== {chunk.ref};")
            for byte_index in range(30):
                shift = (29 - byte_index) * 8
                byte_value = (chunk.value >> shift) & 255
                byte_bits = [Wire(f"{bits}.out[{shift + k}]", (byte_value >> k) & 1) for k in range(8)]

                def payload(width):
                    return c.add(*(c.product(bit, c.constant(1 << k))
                                      for k, bit in enumerate(byte_bits[:width])))

                byte = payload(8)
                live = below(c.add(offset, c.constant(byte_index)), length, 32)
                require_zero(c.product(byte, c.sub(one, live)))
                ascii_byte = c.sub(one, byte_bits[7])
                continuation = c.product(byte_bits[7], c.sub(one, byte_bits[6]))
                prefix2 = c.product(byte_bits[7], byte_bits[6])
                leading2 = c.product(prefix2, c.sub(one, byte_bits[5]))
                prefix3 = c.product(prefix2, byte_bits[5])
                leading3 = c.product(prefix3, c.sub(one, byte_bits[4]))
                prefix4 = c.product(prefix3, byte_bits[4])
                leading4 = c.product(prefix4, c.sub(one, byte_bits[3]))
                require_zero(c.sub(c.add(ascii_byte, continuation, leading2, leading3, leading4), one))
                continuing = c.sub(one, c.eq(remaining, zero))
                require_zero(c.sub(continuation, continuing))
                initial = c.add(c.product(ascii_byte, byte), c.product(leading2, payload(5)),
                                   c.product(leading3, payload(4)), c.product(leading4, payload(3)))
                accumulator = c.choose(continuing, c.add(c.product(accumulator, c.constant(64)), payload(6)), initial)
                c.range(accumulator, bits=21, signed=False)
                minimum = c.choose(continuing, minimum,
                                      c.add(c.product(leading2, c.constant(128)),
                                               c.product(leading3, c.constant(2048)),
                                               c.product(leading4, c.constant(65536))))
                remaining = c.choose(continuing, c.sub(remaining, one),
                                        c.add(leading2, c.product(leading3, c.constant(2)),
                                                 c.product(leading4, c.constant(3))))
                complete = c.eq(remaining, zero)
                require_zero(c.product(complete, below(accumulator, minimum, 21)))
                c.lines.append(f"{below(accumulator, c.constant(0x110000), 21).ref} === 1;")
                surrogate = c.product(c.sub(one, below(accumulator, c.constant(0xD800), 21)),
                                         below(accumulator, c.constant(0xE000), 21))
                require_zero(c.product(complete, surrogate))
                codepoint = c.choose(complete, accumulator, zero)
                is_digit, digit = classify(codepoint)
                consume(codepoint, c.product(live, complete), is_digit, digit)
            return [state, previous_minus, negative, magnitude, guard, sticky, factor, count,
                    remaining, accumulator, minimum, *outputs]

        for chunk_index, chunk in enumerate(chunks):
            inputs = [chunk, text_length, self.constant(chunk_index * 30), state, previous_minus,
                      negative, magnitude, guard, sticky, factor, count, remaining, accumulator, minimum, *outputs]
            result = self.subcircuit(f"TextNumberChunk{len(numbers)}", inputs, process_chunk)
            (state, previous_minus, negative, magnitude, guard, sticky, factor,
             count, remaining, accumulator, minimum, *outputs) = result
            c = self
        require_zero(remaining)
        consume(zero, one, zero, zero)
        require_zero(c.sub(count, number_count))
        for actual, expected in zip(outputs, numbers):
            require_zero(c.sub(actual, expected))

    def gaussian(self, residual, scale):
        # exp(-z^2/2), with tails below 1/SCALE represented as zero.
        # Range reduction plus a degree-six Taylor polynomial and ten squares.
        bound = self.product(self.constant(8), scale)
        magnitude = self.absolute(residual)
        inside = self.lt(magnitude, bound)
        z = self.divide(self.minimum(magnitude, bound), scale)
        t = self.quotient(self.multiply(z, z), self.constant(2 * 1024))
        term = self.constant(SCALE)
        result = term
        for degree in range(1, 7):
            term = self.quotient(self.multiply(term, t), self.constant(degree))
            result = self.add(result, term) if degree % 2 == 0 else self.sub(result, term)
        for _ in range(10):
            result = self.multiply(result, result)
        return self.product(inside, result)

    def ranks(self, values, masks):
        ranks = []
        for i, value in enumerate(values):
            terms = []
            for j, other in enumerate(values):
                precedes = self.lt(other, value)
                if j < i:
                    precedes = self.add(precedes, self.eq(other, value))
                terms.append(self.product(masks[j], precedes))
            ranks.append(self.add(*terms))
        return ranks

    def median(self, values, masks):
        count = self.add(*masks)
        lower = self.quotient(self.maximum(self.sub(count, self.constant(1)), self.constant(0)), self.constant(2))
        upper = self.quotient(count, self.constant(2))
        ranks = self.ranks(values, masks)
        low_terms, high_terms = [], []
        for value, mask, rank in zip(values, masks, ranks):
            low_terms.append(self.product(value, self.product(mask, self.eq(rank, lower))))
            high_terms.append(self.product(value, self.product(mask, self.eq(rank, upper))))
        return self.quotient(self.add(*low_terms, *high_terms), self.constant(2))

    def weighted_median(self, values, weights):
        total = self.add(*weights)
        terms = []
        for i, value in enumerate(values):
            terms_before = []
            for j, other in enumerate(values):
                precedes = self.lt(other, value)
                if j < i:
                    precedes = self.add(precedes, self.eq(other, value))
                terms_before.append(self.product(weights[j], precedes))
            before = self.product(self.constant(2), self.add(*terms_before))
            through = self.add(before, self.product(self.constant(2), weights[i]))
            crosses = self.product(self.lt(before, total), self.sub(self.constant(1), self.lt(through, total)))
            terms.append(self.product(value, crosses))
        return self.add(*terms)

    def publish(self, value):
        self.lines.append(f"claimed[{len(self.claimed)}] === {value.ref};")
        self.claimed.append(value.value)

    def source(self):
        return "\n".join([
            "// SemanticTruth batch circuit. Generated from fixed_point_circuit.py and semantic_proof.py.",
            HELPERS,
            *self._templates.values(),
            "template SemanticBatch() {",
            f"signal private input witness[{len(self.witness)}];",
            f"signal input claimed[{len(self.claimed)}];",
            "signal output is_valid;",
            f"signal v[{self._counter}];",
            *(f"component {name}[{count}];" for name, count in self._components.items()),
            *self.lines,
            "is_valid <== 1;",
            "}",
            "component main = SemanticBatch();",
        ])
