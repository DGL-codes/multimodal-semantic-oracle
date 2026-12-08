"""Chapter 5 batch proofs for the Chapter 4 numerical, text and Beta pipelines.

SBERT vectors are supplied as witnesses. Numeric extraction is constrained
against the private UTF-8 reports. Old Beta state and arithmetic hints stay private.
The public signals contain only the selected outputs and updated reliabilities.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, localcontext
from pathlib import Path
from filelock import FileLock

from .fixed_point_circuit import Circuit, SCALE, FIELD, BITS
from .hybrid_text_alignment import NUMERIC_PATTERN, extract_numeric_values


VERSION = "semantic_batch_v1"
CHUNK_BYTES = 30


def _chunks(text, count):
    raw = str(text).encode("utf-8")
    if len(raw) > count * CHUNK_BYTES:
        raise ValueError("text exceeds the circuit's declared byte capacity")
    raw = raw.ljust(count * CHUNK_BYTES, b"\0")
    return [int.from_bytes(raw[i:i + CHUNK_BYTES], "big") for i in range(0, len(raw), CHUNK_BYTES)]


def _fixed_text_numbers(text):
    """Round decimal tokens once at the circuit's existing fixed-point precision."""
    result = []
    for match in NUMERIC_PATTERN.finditer(str(text)):
        token = match.group()
        with localcontext() as context:
            context.prec = len(token) + 20
            result.append(round(Decimal(token) * SCALE))
    return result


def prepare_batch(finder, numeric_df, text_df, sources):
    source_index = {source: i for i, source in enumerate(sources)}
    numeric, textual = [], []
    for object_id, group in numeric_df.groupby("object", sort=True):
        group = group.dropna(subset=["fact"])
        if not group.empty:
            numeric.append({
                "object": str(object_id),
                "sources": [source_index[str(s)] for s in group.website],
                "values": group.fact.astype(float).tolist(),
            })
    for object_id, group in text_df.groupby("object", sort=True):
        texts = group.fact.astype(str).tolist()
        vectors = finder._encode_texts(texts)
        textual.append({
            "object": str(object_id),
            "sources": [source_index[str(s)] for s in group.website],
            "texts": texts,
            "vectors": vectors.tolist(),
            "numbers": [finder._extract_numeric_values(text) for text in texts],
        })
    batch_indices = {str(index) for frame in (numeric_df, text_df) for index in frame.get("batch_index", [])}
    if len(batch_indices) > 1:
        raise ValueError("one arithmetic proof must correspond to exactly one batch")
    return {
        "batch_index": next(iter(batch_indices), "0"),
        "sources": list(sources),
        "state": [dict(finder.source_state[source]) for source in sources],
        "numeric": numeric,
        "textual": textual,
        "parameters": {
            "tukey_c": finder.tukey_c, "irls_max_iter": finder.irls_max_iter,
            "convergence_tol": finder.convergence_tol, "rel_gate_frac": finder.rel_gate_frac,
            "numeric_tol": max(finder.numeric_tol, 1e-12),
            "semantic_numeric_alpha": finder.semantic_numeric_alpha, "eta": finder.eta,
        },
    }


def batch_shape(batch):
    return {
        "batch_index": batch.get("batch_index", "0"),
        "sources": batch["sources"],
        "parameters": batch["parameters"],
        "numeric": [{"object": group["object"], "sources": group["sources"]} for group in batch["numeric"]],
        "textual": [{
            "object": group["object"], "sources": group["sources"],
            "dimension": len(group["vectors"][0]),
            "number_count": max(1, max(map(len, group["numbers"]))),
            "chunk_count": max(1, math.ceil(max(len(text.encode("utf-8")) for text in group["texts"]) / CHUNK_BYTES)),
        } for group in batch["textual"]],
    }


def dummy_batch(shape):
    """Regenerate the same circuit without possessing any private reports."""
    return {
        "batch_index": shape.get("batch_index", "0"),
        "sources": shape["sources"], "parameters": shape["parameters"],
        "state": [{"alpha": 1.0, "beta": 1.0} for _ in shape["sources"]],
        "numeric": [dict(group, values=[0.0] * len(group["sources"])) for group in shape["numeric"]],
        "textual": [dict(
            group, texts=[""] * len(group["sources"]),
            vectors=[[1.0] + [0.0] * (group["dimension"] - 1) for _ in group["sources"]],
            numbers=[[] for _ in group["sources"]],
        ) for group in shape["textual"]],
    }


def validate_shape(shape):
    sources = shape["sources"]
    if not 0 < len(sources) <= 128 or len(set(sources)) != len(sources):
        raise ValueError("a proof requires 1..128 distinct source identifiers")
    if len(shape["numeric"]) + len(shape["textual"]) > 64:
        raise ValueError("a proof supports at most 64 channel objects")
    if not 1 <= shape["parameters"]["irls_max_iter"] <= 32:
        raise ValueError("proof IRLS capacity must be between 1 and 32")
    for group in shape["numeric"] + shape["textual"]:
        if not 1 <= len(group["sources"]) <= 128:
            raise ValueError("an object requires 1..128 reports")
        if any(not isinstance(i, int) or not 0 <= i < len(sources) for i in group["sources"]):
            raise ValueError("invalid report source index")
    for group in shape["textual"]:
        if not (1 <= group["dimension"] <= 4096 and 1 <= group["number_count"] <= 32 and 1 <= group["chunk_count"] <= 256):
            raise ValueError("text witness exceeds the supported circuit capacity")


@dataclass
class PreparedProof:
    circuit: Circuit
    shape: dict
    public: dict
    numeric_truth: dict
    text_truth: dict
    numeric_scores: dict
    text_scores: dict
    state: dict


def build_batch(batch, shape=None):
    shape = shape or batch_shape(batch)
    validate_shape(shape)
    c = Circuit()
    context_value = int.from_bytes(hashlib.sha256(json.dumps(shape, sort_keys=True, separators=(",", ":")).encode()).digest(), "big") % FIELD
    context = c.private(context_value, bits=254, signed=False)
    c.publish(context)
    zero, one, unit = c.constant(0), c.constant(1), c.constant(SCALE)
    p = batch["parameters"]
    epsilon = c.fixed(max(p["convergence_tol"], 1.0 / SCALE))
    alpha = c.fixed(p["semantic_numeric_alpha"])
    old_state = [(c.private(round(s["alpha"] * SCALE), bits=80, signed=False),
                  c.private(round(s["beta"] * SCALE), bits=80, signed=False)) for s in batch["state"]]
    reliabilities = []
    for a, b in old_state:
        c.lines.extend([f"{c.lt(zero, a).ref} === 1;", f"{c.lt(zero, b).ref} === 1;"])
        reliabilities.append(c.divide(a, c.add(a, b)))
    num_scores, txt_scores = {}, {}
    numeric_truth, text_truth = {}, {}

    def mean(values, masks):
        count = c.add(*masks)
        return c.quotient(c.add(*(c.product(v, m) for v, m in zip(values, masks))), c.maximum(count, one))

    def score_scale(residuals, masks):
        center = mean(residuals, masks)
        variance = mean([c.multiply(c.sub(r, center), c.sub(r, center)) for r in residuals], masks)
        median = c.median([c.absolute(r) for r in residuals], masks)
        return c.maximum(c.maximum(c.multiply(c.fixed(1.4826), median), c.root(variance)), epsilon)

    def record(destination, source, object_id, score, mask):
        destination.setdefault((source, object_id), []).append((score, mask))

    c.lines.append("// C_NUM: gating, median initialization, IRLS, final consistency.")
    for group in batch["numeric"]:
        values = [c.private(round(value * SCALE), bits=80) for value in group["values"]]
        weights = [c.maximum(reliabilities[s], c.fixed(1e-8)) for s in group["sources"]]
        gate = c.maximum(c.multiply(mean(weights, [one] * len(weights)), c.fixed(p["rel_gate_frac"])), c.fixed(1e-8))
        masks = [c.sub(one, c.lt(weight, gate)) for weight in weights]
        base_weights = [c.product(w, mask) for w, mask in zip(weights, masks)]
        initial = c.weighted_median(values, base_weights)
        center, stopped = initial, zero
        for _ in range(p["irls_max_iter"]):
            residuals = [c.sub(value, center) for value in values]
            mad = c.median([c.absolute(r) for r in residuals], masks)
            sigma = c.maximum(c.multiply(c.fixed(1.4826), mad), epsilon)
            cutoff = c.maximum(c.multiply(c.fixed(p["tukey_c"]), sigma), one)
            robust_weights = []
            for residual, weight in zip(residuals, base_weights):
                u = c.divide(c.minimum(c.absolute(residual), cutoff), cutoff)
                bisquare = c.sub(unit, c.multiply(u, u))
                robust_weights.append(c.multiply(weight, c.multiply(bisquare, bisquare)))
            total = c.add(*robust_weights)
            updated = c.quotient(c.add(*(c.product(v, w) for v, w in zip(values, robust_weights))), c.maximum(total, one))
            degenerate = c.add(c.sub(one, c.lt(epsilon, sigma)), c.sub(one, c.lt(one, total)))
            fallback = c.sub(one, c.eq(degenerate, zero))
            updated = c.choose(fallback, initial, updated)
            converged = c.lt(c.absolute(c.sub(updated, center)), epsilon)
            center = c.choose(stopped, center, updated)
            stopped = c.sub(one, c.eq(c.add(stopped, fallback, converged), zero))
        if not any(mask.value for mask in masks):
            raise ValueError("a numerical object has no retained source")
        numeric_truth[group["object"]] = center
        residuals = [c.sub(value, center) for value in values]
        scale = score_scale(residuals, masks)
        for source, residual, mask in zip(group["sources"], residuals, masks):
            record(num_scores, source, group["object"], c.gaussian(residual, scale), mask)

    c.lines.append("// C_TXT: UTF-8 numeric extraction, vector cosine, affinity, voting and consistency.")
    for group, layout in zip(batch["textual"], shape["textual"]):
        count = len(group["sources"])
        width, chunks = layout["number_count"], layout["chunk_count"]
        vectors = [[c.private(round(v * SCALE), bits=80) for v in vector] for vector in group["vectors"]]
        numbers, lengths, slots, text_lengths, text_chunks = [], [], [], [], []
        for text, numeric, vector in zip(group["texts"], group["numbers"], vectors):
            if numeric != extract_numeric_values(text):
                raise ValueError("numeric witness must match the numbers extracted from its report text")
            norm = c.dot(vector, vector)
            normalized = c.lt(c.absolute(c.sub(norm, unit)), c.constant(2 * layout["dimension"] + 1))
            c.lines.append(f"{c.add(c.eq(norm, zero), normalized).ref} === 1;")
            length = c.private(len(numeric), bits=32, signed=False)
            c.lines.append(f"{c.lt(length, c.constant(width + 1)).ref} === 1;")
            lengths.append(length)
            slots.append([c.lt(c.constant(k), length) for k in range(width)])
            fixed_numbers = _fixed_text_numbers(text)
            numbers.append([c.private(v, bits=80) for v in fixed_numbers + [0] * (width - len(fixed_numbers))])
            text_length = c.private(len(text.encode("utf-8")), bits=32, signed=False)
            c.lines.append(f"{c.lt(text_length, c.constant(chunks * CHUNK_BYTES + 1)).ref} === 1;")
            text_lengths.append(text_length)
            text_chunks.append([c.private(v, bits=240, signed=False) for v in _chunks(text, chunks)])
            c.constrain_text_numbers(text_chunks[-1], text_length, numbers[-1], length)
        similarities = [[None] * count for _ in range(count)]
        affinity = [[None] * count for _ in range(count)]

        def directional(i, j):
            scores = []
            for k in range(width):
                # Preserve the existing text matcher's denominator floor.
                denom = c.maximum(c.absolute(numbers[i][k]), c.fixed(1e-8))
                scale = c.maximum(c.multiply(denom, c.fixed(p["numeric_tol"])), one)
                bound = c.product(c.constant(8), scale)
                best = bound
                for position in range(width):
                    distance = c.minimum(c.absolute(c.sub(numbers[i][k], numbers[j][position])), bound)
                    best = c.minimum(best, c.choose(slots[j][position], distance, bound))
                scores.append(c.product(slots[i][k], c.gaussian(best, scale)))
            return c.choose(c.eq(lengths[i], zero), unit, c.quotient(c.add(*scores), c.maximum(lengths[i], one)))

        for i in range(count):
            similarities[i][i], affinity[i][i] = unit, unit
            for j in range(i + 1, count):
                semantic = c.maximum(c.minimum(c.dot(vectors[i], vectors[j]), unit), c.constant(-SCALE))
                numeric = c.quotient(c.add(directional(i, j), directional(j, i)), c.constant(2))
                hybrid = c.add(c.multiply(alpha, semantic), c.multiply(c.sub(unit, alpha), numeric))
                any_numbers = c.sub(one, c.eq(c.add(lengths[i], lengths[j]), zero))
                pair = c.choose(any_numbers, hybrid, semantic)
                similarities[i][j] = similarities[j][i] = semantic
                affinity[i][j] = affinity[j][i] = pair
        votes = [c.add(*(c.multiply(affinity[i][j], reliabilities[group["sources"][j]])
                         for j in range(count) if i != j)) for i in range(count)]
        best, selected = votes[0], [one] + [zero] * (count - 1)
        for i in range(1, count):
            better = c.lt(best, votes[i])
            best = c.choose(better, votes[i], best)
            selected = [c.product(flag, c.sub(one, better)) for flag in selected]
            selected[i] = better
        selected_length = c.add(*(c.product(flag, length) for flag, length in zip(selected, lengths)))
        aligned = [c.eq(length, selected_length) for length in lengths]
        weights = [c.product(reliabilities[source], mask) for source, mask in zip(group["sources"], aligned)]
        semantics = [c.maximum(c.add(*(c.product(selected[j], similarities[i][j]) for j in range(count))), zero)
                     for i in range(count)]
        numeric_scores = [[] for _ in range(count)]
        for k in range(width):
            values = [row[k] for row in numbers]
            consensus = c.weighted_median(values, weights)
            residuals = [c.sub(value, consensus) for value in values]
            scale = score_scale(residuals, aligned)
            for i in range(count):
                numeric_scores[i].append(c.product(c.lt(c.constant(k), selected_length), c.gaussian(residuals[i], scale)))
        for i, source in enumerate(group["sources"]):
            numerical = c.quotient(c.add(*numeric_scores[i]), c.maximum(selected_length, one))
            combined = c.add(c.multiply(alpha, semantics[i]), c.multiply(c.sub(unit, alpha), numerical))
            use_numeric = c.product(aligned[i], c.sub(one, c.eq(selected_length, zero)))
            record(txt_scores, source, group["object"], c.choose(use_numeric, combined, semantics[i]), one)
        selected_text_length = c.add(*(c.product(flag, length) for flag, length in zip(selected, text_lengths)))
        selected_chunks = [c.add(*(c.product(selected[i], text_chunks[i][k]) for i in range(count))) for k in range(chunks)]
        winner = next(i for i, flag in enumerate(selected) if flag.value)
        text_truth[group["object"]] = (group["texts"][winner], selected_text_length, selected_chunks)

    def collapse(scores):
        return {key: (mean([s for s, _ in entries], [m for _, m in entries]),
                      c.sub(one, c.eq(c.add(*(m for _, m in entries)), zero))) for key, entries in scores.items()}

    c.lines.append("// C_REL: combine channels per object, average objects, update Beta state.")
    num_scores, txt_scores = collapse(num_scores), collapse(txt_scores)
    updated_state, updated_reliabilities = {}, []
    objects = sorted({group["object"] for group in batch["numeric"] + batch["textual"]})
    for source, (old_a, old_b) in enumerate(old_state):
        object_scores, object_masks = [], []
        for object_id in objects:
            n_score, n_mask = num_scores.get((source, object_id), (zero, zero))
            t_score, t_mask = txt_scores.get((source, object_id), (zero, zero))
            object_scores.append(mean([n_score, t_score], [n_mask, t_mask]))
            object_masks.append(c.sub(one, c.eq(c.add(n_mask, t_mask), zero)))
        epoch_score = mean(object_scores, object_masks)
        available = c.sub(one, c.eq(c.add(*object_masks), zero))
        new_a = c.add(old_a, c.product(available, c.multiply(c.fixed(p["eta"]), epoch_score)))
        new_b = c.add(old_b, c.product(available, c.multiply(c.fixed(p["eta"]), c.sub(unit, epoch_score))))
        updated_r = c.divide(new_a, c.add(new_a, new_b))
        updated_reliabilities.append(updated_r)
        updated_state[batch["sources"][source]] = {
            "alpha": new_a.value / SCALE, "beta": new_b.value / SCALE,
            "proven_reliability": updated_r.value / SCALE,
        }

    for value in numeric_truth.values():
        c.publish(value)
    for _, length, chunks in text_truth.values():
        c.publish(length)
        for chunk in chunks:
            c.publish(chunk)
    for value in updated_reliabilities:
        c.publish(value)
    output_wires = [context, *numeric_truth.values()]
    for _, length, chunks in text_truth.values():
        output_wires.extend([length, *chunks])
    output_wires.extend(updated_reliabilities)
    c.publish(c.field_hash(output_wires))
    public = {
        "numeric_truth": {key: str(value.value) for key, value in numeric_truth.items()},
        "text_truth": {key: value[0] for key, value in text_truth.items()},
        "reliability": {source: str(value.value) for source, value in zip(batch["sources"], updated_reliabilities)},
    }

    def decoded_scores(scores):
        result = {}
        for (source, object_id), (score, available) in scores.items():
            if available.value:
                result.setdefault(batch["sources"][source], {})[object_id] = score.value / SCALE
        return result

    return PreparedProof(c, shape, public, {key: value.value / SCALE for key, value in numeric_truth.items()},
                         public["text_truth"], decoded_scores(num_scores), decoded_scores(txt_scores), updated_state)


def public_signals(shape, public):
    expected_keys = {
        "numeric_truth": {group["object"] for group in shape["numeric"]},
        "text_truth": {group["object"] for group in shape["textual"]},
        "reliability": set(shape["sources"]),
    }
    if not isinstance(public, Mapping) or set(public) != set(expected_keys):
        raise ValueError("public outputs must contain exactly the three declared channels")
    for channel, keys in expected_keys.items():
        values = public[channel]
        if not isinstance(values, Mapping) or set(values) != keys:
            raise ValueError(f"public {channel} identifiers must match the circuit shape")
    context = int.from_bytes(hashlib.sha256(json.dumps(shape, sort_keys=True, separators=(",", ":")).encode()).digest(), "big") % FIELD
    result = [1, context]
    for group in shape["numeric"]:
        value = int(public["numeric_truth"][group["object"]])
        if not -(2 ** (BITS - 1)) <= value < 2 ** (BITS - 1):
            raise ValueError("public numeric answer is outside the signed circuit domain")
        result.append(value)
    for group in shape["textual"]:
        text = public["text_truth"][group["object"]]
        result.append(len(text.encode("utf-8")))
        result.extend(_chunks(text, group["chunk_count"]))
    for source in shape["sources"]:
        value = int(public["reliability"][source])
        if not 0 <= value <= SCALE:
            raise ValueError("public reliability must be in [0, SCALE]")
        result.append(value)
    state = 0
    for value in result[1:]:
        state = (state + value) % FIELD
        for round_index in range(91):
            constant = int.from_bytes(hashlib.sha256(f"LASO-MiMC7-{round_index}".encode()).digest(), "big") % FIELD
            state = pow(state + constant, 7, FIELD)
    result.append(state)
    return [str(value % FIELD) for value in result]


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class SemanticBatchProofEngine:
    def __init__(self, circuits_dir=None):
        self.directory = Path(circuits_dir or Path(__file__).parent / "circuits").resolve()
        candidates = [os.environ.get("TRUTHFINDER_NODE_BIN"), shutil.which("node"),
                      str(Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe")]
        self.node = next((path for path in candidates if path and Path(path).is_file()), None)
        if self.node is None:
            raise FileNotFoundError("Node.js is required; install it or set TRUTHFINDER_NODE_BIN")
        self.circom = self.directory / "compile_semantic.cjs"
        self.snarkjs = self.directory / "node_modules/snarkjs/build/cli.cjs"
        self.temp_root = self.directory / "snarkjs_artifacts/semantic_batch_tmp"
        self.temp_root.mkdir(parents=True, exist_ok=True)
        if not self.circom.is_file() or not self.snarkjs.is_file():
            raise FileNotFoundError("Run npm install in decentralized_truth_discovery/core/circuits")

    def run(self, program, *arguments):
        from .zk_proof import _run_cmd
        return _run_cmd([self.node, "--require", str(self.directory / "limit_threads.cjs"),
                         str(program), *map(str, arguments)], cwd=str(self.directory))

    def artifact_directory(self, circuit):
        fingerprint = hashlib.sha256(circuit.source().encode("utf-8")).hexdigest()
        return self.directory / "snarkjs_artifacts" / f"{VERSION}_{fingerprint}"

    def _manifest(self, directory):
        names = ["semantic_batch.circom", "semantic_batch.r1cs", "semantic_batch.wasm",
                 "semantic_batch_final.zkey", "verification_key.json", "Groth16Verifier.sol", "SemanticResultRegistry.sol"]
        return {
            "version": VERSION, "scale": SCALE,
            "compiler": _file_hash(self.circom), "snarkjs": _file_hash(self.snarkjs),
            "dependencies": _file_hash(self.directory / "package-lock.json"),
            "files": {name: _file_hash(directory / name) for name in names},
        }

    def _ready(self, directory, circuit):
        try:
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            expected_source = hashlib.sha256(circuit.source().encode("utf-8")).hexdigest()
            return manifest == self._manifest(directory) and manifest["files"]["semantic_batch.circom"] == expected_source
        except (OSError, ValueError, KeyError):
            return False

    def _powers_of_tau(self, power):
        # Phase 1 is independent of the circuit. Reuse only hash-checked files,
        # so compiling another capacity does not repeat the entire ceremony.
        cache = self.directory / "snarkjs_artifacts/semantic_batch_ptau"
        cache.mkdir(parents=True, exist_ok=True)
        target, metadata = cache / f"power_{power}.ptau", cache / f"power_{power}.json"
        with FileLock(str(cache / f"power_{power}.lock"), timeout=1800):
            if target.is_file() and metadata.is_file():
                saved = json.loads(metadata.read_text(encoding="utf-8"))
                if saved == {"power": power, "sha256": _file_hash(target)}:
                    return target
            # Import a completed setup from this runtime's earlier artifact
            # directories only after snarkjs verifies its curve/ceremony data.
            for candidate in (self.directory / "snarkjs_artifacts").glob("semantic_batch_*/pot_final.ptau"):
                if not (candidate.parent / "manifest.json").is_file():
                    continue
                with candidate.open("rb") as stream:
                    header = stream.read(80)
                field_bytes = int.from_bytes(header[24:28], "little")
                candidate_power = int.from_bytes(header[28 + field_bytes:32 + field_bytes], "little")
                if header[:4] == b"ptau" and candidate_power == power:
                    verification = self.run(self.snarkjs, "powersoftau", "verify", candidate)
                    if "Powers Of tau file OK!" not in verification:
                        continue
                    shutil.copyfile(candidate, target)
                    metadata.write_text(json.dumps({"power": power, "sha256": _file_hash(target)}), encoding="utf-8")
                    return target
            initial, contributed = cache / f"initial_{power}.ptau", cache / f"contributed_{power}.ptau"
            resume = False
            if contributed.is_file():
                verification = self.run(self.snarkjs, "powersoftau", "verify", contributed)
                resume = "Powers Of tau file OK!" in verification
            if not resume:
                self.run(self.snarkjs, "powersoftau", "new", "bn128", power, initial)
                self.run(self.snarkjs, "powersoftau", "contribute", initial, contributed,
                         "--name=local-reproduction", f"-e={secrets.token_hex(64)}")
            self.run(self.snarkjs, "powersoftau", "prepare", "phase2", contributed, target)
            metadata.write_text(json.dumps({"power": power, "sha256": _file_hash(target)}), encoding="utf-8")
            return target

    def ensure_setup(self, circuit):
        directory = self.artifact_directory(circuit)
        directory.mkdir(parents=True, exist_ok=True)
        with FileLock(str(directory / "setup.lock"), timeout=1800):
            if self._ready(directory, circuit):
                return directory
            (directory / "manifest.json").unlink(missing_ok=True)
            source = directory / "semantic_batch.circom"
            source.write_text(circuit.source(), encoding="utf-8", newline="\n")
            r1cs, wasm = directory / "semantic_batch.r1cs", directory / "semantic_batch.wasm"
            self.run(self.circom, source, "-r", r1cs, "-w", wasm)
            info = self.run(self.snarkjs, "r1cs", "info", r1cs)
            import re
            match = re.search(r"Constraints:\s*(\d+)", re.sub(r"\x1b\[[0-9;]*m", "", info))
            if match is None:
                raise RuntimeError(f"cannot determine circuit size: {info}")
            power = max(8, (int(match.group(1)) + len(circuit.claimed) + 1).bit_length())
            final_ptau = self._powers_of_tau(power)
            initial_key, final_key = directory / "semantic_batch_initial.zkey", directory / "semantic_batch_final.zkey"
            self.run(self.snarkjs, "groth16", "setup", r1cs, final_ptau, initial_key)
            self.run(self.snarkjs, "zkey", "contribute", initial_key, final_key,
                     "--name=local-reproduction", f"-e={secrets.token_hex(64)}")
            self.run(self.snarkjs, "zkey", "export", "verificationkey", final_key, directory / "verification_key.json")
            self.run(self.snarkjs, "zkey", "export", "solidityverifier", final_key, directory / "Groth16Verifier.sol")
            signal_count = len(circuit.claimed) + 1
            registry = f'''// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.20;
import "./Groth16Verifier.sol";
contract SemanticResultRegistry is Groth16Verifier {{
    mapping(bytes32 => bool) public accepted;
    event Accepted(bytes32 indexed outputDigest);
    function submitProof(uint[2] calldata a, uint[2][2] calldata b, uint[2] calldata c,
                         uint[{signal_count}] calldata pubSignals) external {{
        require(pubSignals[0] == 1, "invalid aggregation");
        require(this.verifyProof(a, b, c, pubSignals), "invalid proof");
        bytes32 digest = keccak256(abi.encode(pubSignals));
        accepted[digest] = true;
        emit Accepted(digest);
    }}
}}
'''
            (directory / "SemanticResultRegistry.sol").write_text(registry, encoding="utf-8")
            (directory / "manifest.json").write_text(json.dumps(self._manifest(directory), sort_keys=True), encoding="utf-8")
            return directory

    def prove(self, prepared, public=None):
        from .zk_proof import _write_json, _read_json, digest_object
        public = prepared.public if public is None else public
        signals = public_signals(prepared.shape, public)
        directory = self.ensure_setup(prepared.circuit)
        with tempfile.TemporaryDirectory(prefix="prove_", dir=self.temp_root) as temporary:
            temporary = Path(temporary)
            inputs, proof_file, public_file = [temporary / name for name in ("input.json", "proof.json", "public.json")]
            witness_file = temporary / "witness.wtns"
            _write_json(str(inputs), {
                "witness": [str(value % 21888242871839275222246405745257275088548364400416034343698204186575808495617) for value in prepared.circuit.witness],
                "claimed": signals[1:],
            })
            self.run(self.snarkjs, "wtns", "calculate", directory / "semantic_batch.wasm", inputs, witness_file)
            check = self.run(self.snarkjs, "wtns", "check", directory / "semantic_batch.r1cs", witness_file)
            if "WITNESS IS CORRECT" not in check:
                raise RuntimeError("the submitted computation witness does not satisfy the batch circuit")
            self.run(self.snarkjs, "groth16", "prove", directory / "semantic_batch_final.zkey",
                     witness_file, proof_file, public_file)
            proof_json, actual_signals = _read_json(str(proof_file)), _read_json(str(public_file))
        if actual_signals != signals:
            raise RuntimeError("SNARK public signals differ from the submitted algorithm outputs")
        statement = {"method": "SemanticTruthFinder", "shape": prepared.shape, "public": public, "scale": SCALE,
                     "group_id": {"batch_index": prepared.shape["batch_index"]}}
        payload = {
            "scheme": "groth16_semantic_batch_v1", "backend": "snarkjs_groth16",
            "statement": statement, "statement_hash": digest_object(statement),
            "proof_json": proof_json, "public_json": actual_signals,
            "artifact_dir": str(directory), "verification_key_path": str(directory / "verification_key.json"),
            "registry_contract_path": str(directory / "SemanticResultRegistry.sol"),
            "arithmetic_scope": ["numerical", "textual", "reliability"],
            "verification_scope": "aggregation_arithmetic",
            "verified": None, "verification_performed_in_python": False,
        }
        payload["proof_id"] = digest_object(payload)
        return payload

    def verify(self, proof):
        from .zk_proof import _write_json, digest_object
        try:
            statement = proof["statement"]
            if proof.get("scheme") != "groth16_semantic_batch_v1" or statement["scale"] != SCALE or statement["method"] != "SemanticTruthFinder":
                return False
            if proof["statement_hash"] != digest_object(statement):
                return False
            shape, public = statement["shape"], statement["public"]
            validate_shape(shape)
            prepared = build_batch(dummy_batch(shape), shape)
            directory = self.artifact_directory(prepared.circuit)
            if not self._ready(directory, prepared.circuit):
                return False
            if proof["public_json"] != public_signals(shape, public):
                return False
            with tempfile.TemporaryDirectory(prefix="verify_", dir=self.temp_root) as temporary:
                proof_file, public_file = Path(temporary) / "proof.json", Path(temporary) / "public.json"
                _write_json(str(proof_file), proof["proof_json"])
                _write_json(str(public_file), proof["public_json"])
                output = self.run(self.snarkjs, "groth16", "verify", directory / "verification_key.json", public_file, proof_file)
            return "OK!" in output and "Invalid" not in output
        except (KeyError, IndexError, TypeError, ValueError, OverflowError, OSError, RuntimeError):
            return False
