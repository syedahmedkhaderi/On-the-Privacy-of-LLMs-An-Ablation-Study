"""Prepare private MIA splits from an audited checkpoint-to-document projection.

The projection must be reconstructed and reviewed at its protected source.
This program verifies and samples the supplied projection and records the
limits of its overlap audit. It does not approve the projection for a run.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
import hashlib
import heapq
import hmac
import json
import os
import sqlite3
import stat
from tempfile import TemporaryDirectory
from pathlib import Path

from attacks.MIA.hash_ids import hmac_id
from attacks.MIA.score_tokenized import EXPOSURE_METHOD_V3, EXPOSURE_STATUS, reject_duplicate_json_keys
from scripts.run_safety import private_file, publish_json, sha256_file

TOKEN_LENGTH = 256
SHINGLE_LENGTH = 5
TRAIN_FIELDS = {"document_id", "domain", "token_ids", "training_start"}
HOLDOUT_FIELDS = TRAIN_FIELDS - {"training_start"}
SPLIT_LABEL_FIELDS = HOLDOUT_FIELDS | {"source_split"}
SCAN_THRESHOLDS = {"min_tokens": 257, "containment_lt": 0.8, "minhash_lt": 0.8,
                   "sensitivity_containment_lt": 0.5}
DECILES = 10


def rows(path: Path, fields: set[str], digest):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as stream:
        original = os.fstat(stream.fileno())
        if (not stat.S_ISREG(original.st_mode) or original.st_uid != os.getuid()
                or original.st_mode & 0o077):
            raise ValueError("projection must be a regular owner-only file")
        for line in stream:
            digest.update(line)
            row = json.loads(line.decode("utf-8"), object_pairs_hook=reject_duplicate_json_keys)
            if (not isinstance(row, dict) or row.keys() != fields
                    or any(not isinstance(row[field], str) or not row[field] for field in ("document_id", "domain"))
                    or not isinstance(row["token_ids"], list) or not row["token_ids"]
                    or any(type(token) is not int or token < 0 for token in row["token_ids"])):
                raise ValueError("invalid protected projection row")
            if "source_split" in fields and row["source_split"] != "train":
                raise ValueError("split-label member rows must be labelled source_split=train")
            if "training_start" in fields and (
                type(row["training_start"]) is not int or row["training_start"] < 0
            ):
                raise ValueError("invalid training-stream position")
            yield row
        # Hash the consumed stream and reject edits or replacement during the scan.
        expected = (original.st_dev, original.st_ino, original.st_size, original.st_mtime_ns,
                    original.st_ctime_ns)
        for observed in (os.fstat(stream.fileno()), path.stat()):
            if (observed.st_dev, observed.st_ino, observed.st_size, observed.st_mtime_ns,
                    observed.st_ctime_ns) != expected:
                raise ValueError("projection changed during preparation")


def shingles(tokens):
    return {tuple(tokens[i:i + SHINGLE_LENGTH])
            for i in range(len(tokens) - SHINGLE_LENGTH + 1)}


def token_digest(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).digest()


def window(tokens, selection_key):
    offset = int(selection_key, 16) % (len(tokens) - TOKEN_LENGTH + 1)
    return tokens[offset:offset + TOKEN_LENGTH]


def prepare(training: Path, holdout: Path, key_path: Path, output: Path, *,
            domain: str, cutoff: int, seed: int, pilot_size: int = 100, primary_size: int = 1000):
    if min(cutoff, pilot_size, primary_size) <= 0 or seed < 0 or not domain:
        raise ValueError("invalid split settings")
    for path in (training, holdout, key_path):
        private_file(path)
    if output.exists():
        raise FileExistsError("preparation output already exists")
    training_digest, holdout_digest = hashlib.sha256(), hashlib.sha256()
    needed = pilot_size + primary_size
    key = key_path.read_bytes()
    if len(key) < 32:
        raise ValueError("the protected identifier key needs at least 32 bytes")

    def identity(row):
        doc = hmac_id(json.dumps([domain, row["document_id"]]), key)
        return doc, hmac_id(f"window:{seed}:{doc}", key)

    candidates = {}
    inverted = defaultdict(list)
    holdout_ids, holdout_digests, holdout_windows = set(), set(), set()
    excluded = {"holdout_short": 0, "holdout_duplicate": 0, "holdout_exposed_or_overlapping": 0,
                "training_short_or_partial": 0, "training_duplicate": 0}
    for row in rows(holdout, HOLDOUT_FIELDS, holdout_digest):
        if row["domain"] != domain:
            raise ValueError("holdout projection contains an unexpected domain")
        tokens = row["token_ids"]
        if len(tokens) < TOKEN_LENGTH:
            excluded["holdout_short"] += 1
            continue
        doc, rank = identity(row)
        selected = window(tokens, rank)
        exact = token_digest(tokens)
        selected_digest = token_digest(selected)
        if doc in holdout_ids or exact in holdout_digests or selected_digest in holdout_windows:
            excluded["holdout_duplicate"] += 1
            continue
        holdout_ids.add(doc)
        holdout_digests.add(exact)
        holdout_windows.add(selected_digest)
        full_shingles = shingles(tokens)
        selected_shingles = full_shingles if len(tokens) == TOKEN_LENGTH else shingles(selected)
        candidates[doc] = (rank, selected, full_shingles, selected_shingles)
        # Every selected window shingle already occurs in the full document.
        for shingle in full_shingles:
            inverted[shingle].append(doc)

    members = []
    overlapping = set()
    last_end = 0
    eligible_members = 0
    # Keep the exact duplicate ledger on disk and retain only the selected windows in memory.
    # A scratch file contains keyed digests, never document text or token sequences.
    with TemporaryDirectory(prefix=".mia-prep-", dir=output.parent) as scratch:
        ledger = Path(scratch) / "seen.sqlite"
        os.close(os.open(ledger, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        with closing(sqlite3.connect(ledger)) as db:
            db.execute("PRAGMA cache_size = -8192")
            db.execute(
                "CREATE TABLE seen (document BLOB PRIMARY KEY, document_content BLOB NOT NULL UNIQUE, "
                "window_content BLOB NOT NULL UNIQUE) WITHOUT ROWID"
            )
            for row in rows(training, TRAIN_FIELDS, training_digest):
                if row["domain"] != domain:
                    raise ValueError("training projection contains an unexpected domain")
                start, tokens = row["training_start"], row["token_ids"]
                if start < last_end:
                    raise ValueError("training projection is unordered or has overlapping token spans")
                last_end = start + len(tokens)
                if start >= cutoff:
                    continue
                exposed = tokens if last_end <= cutoff else tokens[:cutoff - start]
                doc, rank = identity(row)
                if doc in candidates:
                    overlapping.add(doc)
                exposed_shingles = shingles(exposed)
                possible = set()
                for shingle in exposed_shingles:
                    possible.update(inverted.get(shingle, ()))
                for other in possible - overlapping:
                    _, _, other_shingles, other_window_shingles = candidates[other]
                    # Full-document Jaccard or high containment of the evaluated window.
                    if (5 * len(other_shingles & exposed_shingles) >= 4 * len(other_shingles | exposed_shingles)
                            or 5 * len(other_window_shingles & exposed_shingles) >= 4 * len(other_window_shingles)):
                        overlapping.add(other)
                if len(tokens) < TOKEN_LENGTH or last_end > cutoff:
                    excluded["training_short_or_partial"] += 1
                    continue
                selected_window = window(tokens, rank)
                exact = hmac.digest(key, token_digest(tokens), "sha256")
                window_digest = (
                    exact if len(tokens) == TOKEN_LENGTH
                    else hmac.digest(key, token_digest(selected_window), "sha256")
                )
                cursor = db.execute("INSERT OR IGNORE INTO seen VALUES (?, ?, ?)",
                                    (bytes.fromhex(doc), exact, window_digest))
                if cursor.rowcount == 0:
                    excluded["training_duplicate"] += 1
                    continue
                eligible_members += 1
                entry = (-int(rank, 16), rank, doc, selected_window)
                if len(members) < needed:
                    heapq.heappush(members, entry)
                else:
                    heapq.heappushpop(members, entry)

    excluded["holdout_exposed_or_overlapping"] = len(overlapping)
    eligible_nonmembers = len(candidates) - len(overlapping)
    if eligible_members < needed or eligible_nonmembers < needed:
        raise ValueError("insufficient eligible independent documents for disjoint splits")
    source_hashes = {"training_projection": training_digest.hexdigest(),
                     "holdout_projection": holdout_digest.hexdigest()}
    nonmembers = heapq.nsmallest(
        needed, ((rank, doc, selected) for doc, (rank, selected, _, _) in candidates.items()
                 if doc not in overlapping),
    )
    selected = [nonmembers, sorted((rank, doc, tokens) for _, rank, doc, tokens in members)]

    output.mkdir(mode=0o700, exist_ok=False)
    hashes = {}
    for name, start, end in (("pilot", 0, pilot_size), ("primary", pilot_size, needed)):
        path = output / f"{name}.jsonl"
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w",
                       encoding="utf-8") as stream:
            for label, pool in enumerate(selected):
                for rank, doc, tokens in pool[start:end]:
                    stream.write(json.dumps({
                        "example_id_hash": rank, "document_id_hash": doc, "token_ids": tokens,
                        "membership_label": label,
                        "exposure_status": ("checkpoint_member_confirmed" if label else
                                            "source_holdout_no_overlap_verified"),
                    }, separators=(",", ":")) + "\n")
        hashes[name] = sha256_file(path)
    publish_json(output / "preparation.json", {
        "schema": "cycleA.mia.projection_preparation.v1",
        "source_hashes": source_hashes, "split_hashes": hashes, "domain": domain,
        "checkpoint_token_cutoff": cutoff, "seed": seed, "token_length": TOKEN_LENGTH,
        "class_counts": {"pilot": pilot_size, "primary": primary_size},
        "eligible_before_sampling": {"member": eligible_members, "nonmember": eligible_nonmembers},
        "exclusions": excluded,
        "overlap_scope": "supplied exposure projection only",
        "overlap_rule": "document ID, 5-token shingle Jaccard or window containment >= 0.8",
        "window_rule": "keyed uniform-offset modulo eligible positions, no added special tokens",
        "requires_owner_verification_of_projection_and_tokenizer": True,
    })


def percentile_edges(lengths, parts=DECILES):
    """Linear-interpolation quantile edges (numpy default), p0..p100 in equal steps."""
    ordered = sorted(lengths)
    edges = []
    for step in range(parts + 1):
        position = (len(ordered) - 1) * step / parts
        low = int(position)
        high = min(low + 1, len(ordered) - 1)
        edges.append(ordered[low] + (ordered[high] - ordered[low]) * (position - low))
    return edges


def decile_of(length, edges):
    if length < edges[0] or length > edges[-1]:
        return None
    return bisect_right(edges[1:-1], length)


def load_pinned_json(path: Path, expected_sha256: str):
    private_file(path)
    if sha256_file(path) != expected_sha256:
        raise ValueError("pinned input does not match its expected SHA-256")
    return json.loads(path.read_text(), object_pairs_hook=reject_duplicate_json_keys)


def prepare_split_label(members: Path, holdout: Path, key_path: Path, output: Path, *,
                        domain: str, seed: int, allowlist: Path, allowlist_sha256: str,
                        scan_report: Path, scan_report_sha256: str,
                        pilot_size: int = 100, primary_size: int = 445):
    """Split-label design: members are train-split documents, nonmembers are the scan survivors.

    Every allowlisted holdout document is used (pilot_size + primary_size must equal the allowlist
    size). Members are HMAC-ranked within holdout length deciles and matched per decile and split.
    """
    if min(pilot_size, primary_size) <= 0 or seed < 0 or not domain:
        raise ValueError("invalid split settings")
    for path in (members, holdout, key_path):
        private_file(path)
    if output.exists():
        raise FileExistsError("preparation output already exists")
    listed = load_pinned_json(allowlist, allowlist_sha256)
    scan = load_pinned_json(scan_report, scan_report_sha256)
    if (not isinstance(listed, list) or not isinstance(scan, dict)
            or scan.get("schema") != "cycleA.mia.scan_report.v1"
            or scan.get("thresholds") != SCAN_THRESHOLDS):
        raise ValueError("scan report or allowlist has an unsupported format")
    index_of = {}
    for entry in listed:
        if (not isinstance(entry, dict) or entry.keys() != {"valtest_index", "text_sha256", "tokens"}
                or entry["valtest_index"] in index_of):
            raise ValueError("invalid holdout allowlist entry")
        index_of[entry["valtest_index"]] = entry
    scanned = {doc["valtest_index"]: doc for doc in scan["docs"]}
    if (len(listed) != pilot_size + primary_size or len(scanned) != len(scan["docs"])
            or scanned.keys() != index_of.keys()
            or any(scanned[i]["tokens"] != index_of[i]["tokens"]
                   or scanned[i]["text_sha256"] != index_of[i]["text_sha256"] for i in index_of)):
        raise ValueError("allowlist, scan report and split sizes disagree")
    survivor_counts = {
        "dual_filter_survivors": len(listed),
        "containment_lt_0.5": sum(doc["containment13"] < SCAN_THRESHOLDS["sensitivity_containment_lt"]
                                  for doc in scan["docs"]),
    }
    if (survivor_counts != scan["survivor_counts"]
            or any(doc["tokens"] < SCAN_THRESHOLDS["min_tokens"]
                   or doc["containment13"] >= SCAN_THRESHOLDS["containment_lt"]
                   or doc["minhash_best"] >= SCAN_THRESHOLDS["minhash_lt"] for doc in scan["docs"])):
        raise ValueError("scan report survivor counts or thresholds are inconsistent")
    key = key_path.read_bytes()
    if len(key) < 32:
        raise ValueError("the protected identifier key needs at least 32 bytes")

    def identity(row):
        doc = hmac_id(json.dumps([domain, row["document_id"]]), key)
        return doc, hmac_id(f"window:{seed}:{doc}", key)

    holdout_digest, member_digest = hashlib.sha256(), hashlib.sha256()
    candidates, seen_ids, seen_digests, seen_windows = {}, set(), set(), set()
    inverted = defaultdict(list)
    index_by_doc = {}
    for row in rows(holdout, HOLDOUT_FIELDS, holdout_digest):
        if row["domain"] != domain:
            raise ValueError("holdout projection contains an unexpected domain")
        if not row["document_id"].isdigit() or int(row["document_id"]) not in index_of:
            raise ValueError("holdout row is not on the allowlist")
        index = int(row["document_id"])
        tokens = row["token_ids"]
        if len(tokens) != index_of[index]["tokens"] or len(tokens) < TOKEN_LENGTH:
            raise ValueError("holdout row length disagrees with the allowlist")
        doc, rank = identity(row)
        selected = window(tokens, rank)
        exact, selected_digest = token_digest(tokens), token_digest(selected)
        if doc in seen_ids or exact in seen_digests or selected_digest in seen_windows:
            raise ValueError("holdout contains a duplicate document")
        seen_ids.add(doc), seen_digests.add(exact), seen_windows.add(selected_digest)
        full_shingles = shingles(tokens)
        selected_shingles = full_shingles if len(tokens) == TOKEN_LENGTH else shingles(selected)
        candidates[doc] = (rank, selected, full_shingles, selected_shingles, len(tokens))
        index_by_doc[doc] = index
        for shingle in full_shingles:
            inverted[shingle].append(doc)
    if len(candidates) != len(listed):
        raise ValueError("holdout projection does not cover the allowlist")

    edges = percentile_edges([entry["tokens"] for entry in listed])
    ordered_nonmembers = sorted((rank, doc, selected) for doc, (rank, selected, *_rest) in candidates.items())
    split_of = {}
    need = {"pilot": [0] * DECILES, "primary": [0] * DECILES}
    for position, (rank, doc, _) in enumerate(ordered_nonmembers):
        name = "pilot" if position < pilot_size else "primary"
        split_of[doc] = name
        need[name][decile_of(candidates[doc][4], edges)] += 1
    total_need = [need["pilot"][d] + need["primary"][d] for d in range(DECILES)]

    heaps = [[] for _ in range(DECILES)]
    overlapping = set()
    eligible_members = 0
    excluded = {"member_short": 0, "member_outside_holdout_lengths": 0, "member_duplicate": 0,
                "holdout_exposed_or_overlapping": 0}
    with TemporaryDirectory(prefix=".mia-prep-", dir=output.parent) as scratch:
        ledger = Path(scratch) / "seen.sqlite"
        os.close(os.open(ledger, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        with closing(sqlite3.connect(ledger)) as db:
            db.execute("PRAGMA cache_size = -8192")
            db.execute(
                "CREATE TABLE seen (document BLOB PRIMARY KEY, document_content BLOB NOT NULL UNIQUE, "
                "window_content BLOB NOT NULL UNIQUE) WITHOUT ROWID"
            )
            for row in rows(members, SPLIT_LABEL_FIELDS, member_digest):
                if row["domain"] != domain:
                    raise ValueError("member projection contains an unexpected domain")
                tokens = row["token_ids"]
                doc, rank = identity(row)
                if doc in candidates:
                    overlapping.add(doc)
                member_shingles = shingles(tokens)
                possible = set()
                for shingle in member_shingles:
                    possible.update(inverted.get(shingle, ()))
                for other in possible - overlapping:
                    _, _, other_shingles, other_window_shingles, _ = candidates[other]
                    if (5 * len(other_shingles & member_shingles) >= 4 * len(other_shingles | member_shingles)
                            or 5 * len(other_window_shingles & member_shingles) >= 4 * len(other_window_shingles)):
                        overlapping.add(other)
                if len(tokens) < TOKEN_LENGTH:
                    excluded["member_short"] += 1
                    continue
                bucket = decile_of(len(tokens), edges)
                if bucket is None:
                    excluded["member_outside_holdout_lengths"] += 1
                    continue
                selected_window = window(tokens, rank)
                exact = hmac.digest(key, token_digest(tokens), "sha256")
                window_digest = (exact if len(tokens) == TOKEN_LENGTH
                                 else hmac.digest(key, token_digest(selected_window), "sha256"))
                cursor = db.execute("INSERT OR IGNORE INTO seen VALUES (?, ?, ?)",
                                    (bytes.fromhex(doc), exact, window_digest))
                if cursor.rowcount == 0:
                    excluded["member_duplicate"] += 1
                    continue
                eligible_members += 1
                entry = (-int(rank, 16), rank, doc, selected_window)
                if len(heaps[bucket]) < total_need[bucket]:
                    heapq.heappush(heaps[bucket], entry)
                else:
                    heapq.heappushpop(heaps[bucket], entry)

    excluded["holdout_exposed_or_overlapping"] = len(overlapping)
    if overlapping or any(len(heaps[d]) < total_need[d] for d in range(DECILES)):
        raise ValueError("insufficient eligible independent documents for disjoint splits")

    members_by_split = {"pilot": [], "primary": []}
    members_by_decile = {"pilot": [[] for _ in range(DECILES)], "primary": [[] for _ in range(DECILES)]}
    for d in range(DECILES):
        ranked = sorted((rank, doc, tokens) for _, rank, doc, tokens in heaps[d])
        cut = need["pilot"][d]
        for name, part in (("pilot", ranked[:cut]), ("primary", ranked[cut:])):
            members_by_split[name].extend(part)
            members_by_decile[name][d] = part
    nonmembers_by_split = {"pilot": [], "primary": []}
    for rank, doc, selected in ordered_nonmembers:
        nonmembers_by_split[split_of[doc]].append((rank, doc, selected))

    sensitivity = {}
    for name in ("pilot", "primary"):
        low = [(rank, doc) for rank, doc, _ in nonmembers_by_split[name]
               if scanned[index_by_doc[doc]]["containment13"] < SCAN_THRESHOLDS["sensitivity_containment_lt"]]
        per = [0] * DECILES
        for _, doc in low:
            per[decile_of(candidates[doc][4], edges)] += 1
        matched = [rank for d in range(DECILES) for rank, _doc, _t in members_by_decile[name][d][:per[d]]]
        sensitivity[name] = {"nonmember_example_ids": sorted(rank for rank, _ in low),
                             "member_example_ids": sorted(matched), "per_decile": per}

    output.mkdir(mode=0o700, exist_ok=False)
    hashes = {}
    for name in ("pilot", "primary"):
        path = output / f"{name}.jsonl"
        pools = [sorted(nonmembers_by_split[name]), sorted(members_by_split[name])]
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w",
                       encoding="utf-8") as stream:
            for label, pool in enumerate(pools):
                for rank, doc, tokens in pool:
                    stream.write(json.dumps({
                        "example_id_hash": rank, "document_id_hash": doc, "token_ids": tokens,
                        "membership_label": label,
                        "exposure_status": EXPOSURE_STATUS["split_label"][label],
                    }, separators=(",", ":")) + "\n")
        hashes[name] = sha256_file(path)
    publish_json(output / "preparation.json", {
        "schema": "cycleA.mia.projection_preparation.v3", "exposure_mode": "split_label",
        "exposure_method": EXPOSURE_METHOD_V3,
        "source_hashes": {"training_projection": member_digest.hexdigest(),
                          "holdout_projection": holdout_digest.hexdigest()},
        "split_hashes": hashes, "domain": domain, "seed": seed, "token_length": TOKEN_LENGTH,
        "class_counts": {"pilot": pilot_size, "primary": primary_size},
        "scan_report_sha256": scan_report_sha256, "holdout_allowlist_sha256": allowlist_sha256,
        "scan_thresholds": SCAN_THRESHOLDS, "survivor_counts": survivor_counts,
        "length_deciles": {"edges": edges, "nonmember_counts": need,
                           "member_counts": {name: [len(part) for part in members_by_decile[name]]
                                             for name in members_by_decile}},
        "sensitivity": {"containment_lt_0.5": sensitivity},
        "eligible_before_sampling": {"member": eligible_members, "nonmember": len(candidates)},
        "exclusions": excluded,
        "overlap_scope": "supplied member projection only",
        "overlap_rule": "document ID, 5-token shingle Jaccard or window containment >= 0.8",
        "window_rule": "keyed uniform-offset modulo eligible positions, no added special tokens",
        "member_selection": "keyed rank within holdout length decile, matched per decile and split",
        "requires_owner_verification_of_projection_and_tokenizer": True,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "holdout", "key", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--exposure-mode", choices=("training_order", "split_label"),
                        default="training_order")
    parser.add_argument("--cutoff", type=int)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pilot-size", type=int)
    parser.add_argument("--primary-size", type=int)
    parser.add_argument("--holdout-allowlist", type=Path)
    parser.add_argument("--holdout-allowlist-sha256")
    parser.add_argument("--scan-report", type=Path)
    parser.add_argument("--scan-report-sha256")
    args = parser.parse_args()
    try:
        if args.exposure_mode == "split_label":
            if (args.cutoff is not None or not args.holdout_allowlist or not args.scan_report
                    or not args.holdout_allowlist_sha256 or not args.scan_report_sha256):
                raise ValueError("split_label needs the allowlist and scan report with hashes, and no cutoff")
            prepare_split_label(
                args.training, args.holdout, args.key, args.output, domain=args.domain, seed=args.seed,
                allowlist=args.holdout_allowlist, allowlist_sha256=args.holdout_allowlist_sha256,
                scan_report=args.scan_report, scan_report_sha256=args.scan_report_sha256,
                pilot_size=args.pilot_size or 100, primary_size=args.primary_size or 445)
        else:
            if args.cutoff is None or args.holdout_allowlist or args.scan_report:
                raise ValueError("training_order needs --cutoff and takes no scan inputs")
            prepare(args.training, args.holdout, args.key, args.output,
                    domain=args.domain, cutoff=args.cutoff, seed=args.seed,
                    pilot_size=args.pilot_size or 100, primary_size=args.primary_size or 1000)
    except Exception as error:
        parser.exit(1, f"MIA preparation blocked or failed ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
