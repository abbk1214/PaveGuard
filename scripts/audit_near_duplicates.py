"""Reproducible near-duplicate / data-leakage audit for the committed split.

This script re-derives the evidence behind the leakage-aware split and
writes two artefacts:

* ``reports/research/near-duplicate-audit.json`` — machine-readable evidence;
* ``reports/research/near-duplicate-audit.md``  — human-readable summary.

It answers the ten required evidence questions:

1. total images examined;
2. exact SHA-256 duplicate count;
3. perceptual-hash (16x16 average-hash, aHash) candidate-pair count;
4. NCC-verified near-duplicate pair count (64x64 grayscale, >= 0.75);
5. cluster count and cluster membership;
6. cross-partition near-duplicate pair count;
7. removed image IDs and reasons;
8. final split membership;
9. script/configuration and thresholds used;
10. output hashes and reproducibility instructions.

The pipeline mirrors ``scripts/build_split_manifest.py`` exactly (same
functions, same thresholds from the committed split policy), so the audit
verifies the *committed* manifest rather than inventing a new split.

Usage
-----
    python scripts/audit_near_duplicates.py \
        --root data/raw/RDD2022 \
        --manifest reports/research/split-manifest.json

The dataset images are hashed, so the run takes several minutes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from paveguard.config import SplitPolicy  # noqa: E402
from paveguard.dataset_audit import (  # noqa: E402
    audit_dataset,
    cluster_scenes,
    confirm_clusters_with_ncc,
    normalised_cross_correlation,
    _near_duplicate_pairs,
)
from paveguard.splits import scrub_exact_duplicates  # noqa: E402

DEFAULT_ROOT = REPO_ROOT / "data" / "raw" / "RDD2022"
DEFAULT_MANIFEST = REPO_ROOT / "reports" / "research" / "split-manifest.json"
OUT_JSON = REPO_ROOT / "reports" / "research" / "near-duplicate-audit.json"
OUT_MD = REPO_ROOT / "reports" / "research" / "near-duplicate-audit.md"

PARTITIONS = ("train", "val", "test", "held_out")


def sha256_of_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=OUT_MD)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.root.exists():
        print(f"Dataset root not found: {args.root}", file=sys.stderr)
        return 1
    if not args.manifest.exists():
        print(f"Split manifest not found: {args.manifest}", file=sys.stderr)
        return 1

    root = args.root.resolve()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    policy = manifest["policy"]

    print(f"[1/6] Auditing {root} (SHA-256 + 16x16 aHash for every image)...")
    audit = audit_dataset(root, hash_images=True, hash_size=16)
    records = audit["records"]
    total_images = audit["total_images"]
    print(f"      {total_images} images examined")

    # --- exact byte-identical duplicates (SHA-256) -----------------------
    def relative_path(record) -> str:
        return record.path.resolve().relative_to(root).as_posix()

    digests = {
        relative_path(record): record.sha256
        for record in records
        if record.sha256 is not None
    }
    by_hash: dict[str, list[str]] = defaultdict(list)
    for path, digest in digests.items():
        by_hash[digest].append(path)
    exact_groups = sorted(
        sorted(members) for members in by_hash.values() if len(members) > 1
    )
    _, dropped = scrub_exact_duplicates(digests)
    dropped_set = set(dropped)
    print(f"      {len(exact_groups)} byte-identical duplicate group(s); "
          f"{len(dropped_set)} image(s) dropped")

    # --- perceptual-hash candidate pairs ---------------------------------
    print("[2/6] Finding 16x16 aHash candidate pairs (Hamming <= "
          f"{policy['phash_cluster_threshold']})...")
    candidate_pairs = _near_duplicate_pairs(
        records,
        threshold=policy["phash_cluster_threshold"],
        max_pairs=1_000_000,
    )
    print(f"      {len(candidate_pairs)} candidate pair(s)")

    # --- NCC verification of every candidate pair ------------------------
    print("[3/6] Confirming candidate pairs with 64x64 grayscale NCC "
          f"(>= {policy['ncc_confirmation_threshold']})...")
    path_by_stem = {record.stem: record.path for record in records}
    subset_by_stem = {record.stem: record.subset for record in records}
    ncc_threshold = float(policy["ncc_confirmation_threshold"])
    verified_pairs: list[dict[str, object]] = []
    rejected_pairs: list[dict[str, object]] = []
    for left, right, distance in candidate_pairs:
        ncc = normalised_cross_correlation(
            path_by_stem[left], path_by_stem[right], size=64
        )
        entry = {
            "left": left,
            "right": right,
            "phash_hamming": distance,
            "ncc": round(ncc, 4),
            "subset": subset_by_stem[left],
        }
        if ncc >= ncc_threshold:
            verified_pairs.append(entry)
        else:
            rejected_pairs.append(entry)
    print(f"      {len(verified_pairs)} NCC-verified pair(s); "
          f"{len(rejected_pairs)} rejected")

    # --- reproduce the committed clustering ------------------------------
    print("[4/6] Reproducing committed scene clustering + NCC confirmation...")
    pre_assignments = cluster_scenes(
        records,
        threshold=int(policy["phash_cluster_threshold"]),
        min_cluster_size=int(policy["min_cluster_size"]),
    )
    post_assignments = confirm_clusters_with_ncc(
        pre_assignments, records, ncc_threshold=ncc_threshold
    )

    def cluster_members(assignments: dict[str, str]) -> dict[str, list[str]]:
        groups: dict[str, list[str]] = defaultdict(list)
        for stem, key in assignments.items():
            groups[key].append(stem)
        return {key: sorted(members) for key, members in sorted(groups.items())}

    pre_groups = cluster_members(pre_assignments)
    post_groups = cluster_members(post_assignments)
    pre_multi = {k: v for k, v in pre_groups.items() if len(v) > 1}
    post_multi = {k: v for k, v in post_groups.items() if len(v) > 1}
    print(f"      {len(pre_multi)} multi-member cluster(s) before NCC confirmation, "
          f"{len(post_multi)} after")

    # --- final split membership ------------------------------------------
    print("[5/6] Checking cross-partition contamination...")
    partition_of: dict[str, str] = {}
    for partition in PARTITIONS:
        for path in manifest.get(partition, []):
            partition_of[path] = partition

    stem_to_path = {
        record.stem: relative_path(record) for record in records
    }

    cross_partition_pairs: list[dict[str, object]] = []
    cluster_membership = []
    for key, members in post_multi.items():
        member_paths = [stem_to_path.get(stem, f"<missing:{stem}>") for stem in members]
        partitions = sorted({
            partition_of.get(path, "not-in-manifest") for path in member_paths
        })
        in_manifest = [p for p in partitions if p != "not-in-manifest"]
        cluster_membership.append({
            "cluster": key,
            "size": len(members),
            "members": member_paths,
            "partitions": partitions,
            "cross_partition": len(in_manifest) > 1,
        })
        if len(in_manifest) > 1:
            for left, right in combinations(member_paths, 2):
                if (partition_of.get(left) and partition_of.get(right)
                        and partition_of[left] != partition_of[right]):
                    cross_partition_pairs.append({
                        "left": left,
                        "right": right,
                        "left_partition": partition_of[left],
                        "right_partition": partition_of[right],
                        "cluster": key,
                    })

    # Exact duplicates: the dropped copy is not in any partition, so it
    # cannot contaminate; verify that every surviving member of an exact
    # group is confined to a single partition.
    for group in exact_groups:
        surviving = [p for p in group if p not in dropped_set]
        partitions = sorted({partition_of.get(p, "not-in-manifest") for p in surviving})
        in_manifest = [p for p in partitions if p != "not-in-manifest"]
        if len(in_manifest) > 1:
            cross_partition_pairs.append({
                "left": surviving[0],
                "right": surviving[1],
                "left_partition": in_manifest[0],
                "right_partition": in_manifest[1],
                "cluster": "<exact-duplicate-group>",
            })
    print(f"      {len(cross_partition_pairs)} cross-partition near-duplicate pair(s)")

    # --- assemble evidence ------------------------------------------------
    partition_counts = {
        partition: len(manifest.get(partition, [])) for partition in PARTITIONS
    }
    subset_by_partition: dict[str, Counter] = {}
    for partition in PARTITIONS:
        counter: Counter = Counter()
        for path in manifest.get(partition, []):
            counter[path.split("/")[0]] += 1
        subset_by_partition[partition] = counter

    policy_out = {
        "phash_algorithm": "16x16 average-hash (aHash), 256-bit",
        "phash_cluster_threshold": policy["phash_cluster_threshold"],
        "min_cluster_size": policy["min_cluster_size"],
        "ncc_method": "64x64 grayscale normalised cross-correlation",
        "ncc_confirmation_threshold": policy["ncc_confirmation_threshold"],
        "negative_fraction_tolerance": policy["negative_fraction_tolerance"],
        "held_out_country": policy["held_out_country"],
        "seed": policy["seed"],
        "remove_exact_duplicates": policy["remove_exact_duplicates"],
        "source": "reports/research/split-manifest.json (policy block)",
    }

    evidence = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "scripts/audit_near_duplicates.py",
        "dataset_root": str(root.relative_to(REPO_ROOT)) if root.is_relative_to(REPO_ROOT) else str(root),
        "policy_and_thresholds": policy_out,
        "1_total_images_examined": total_images,
        "2_exact_sha256_duplicates": {
            "duplicate_groups": len(exact_groups),
            "duplicate_groups_detail": exact_groups,
            "images_dropped": len(dropped_set),
            "dropped_paths": sorted(dropped_set),
        },
        "3_perceptual_hash_candidate_pairs": {
            "pair_count": len(candidate_pairs),
            "definition": (
                "pairs of images within one sub-dataset whose 16x16 aHash "
                "Hamming distance is <= "
                f"{policy['phash_cluster_threshold']}"
            ),
        },
        "4_ncc_verified_near_duplicate_pairs": {
            "verified_pair_count": len(verified_pairs),
            "rejected_pair_count": len(rejected_pairs),
            "definition": (
                "candidate pairs with 64x64 grayscale NCC >= "
                f"{ncc_threshold} (both directions verified on actual pixels)"
            ),
            "verified_pairs": verified_pairs,
        },
        "5_clusters": {
            "multi_member_clusters_before_ncc": len(pre_multi),
            "multi_member_clusters_after_ncc": len(post_multi),
            "total_groups_after_ncc": len(post_groups),
            "membership": cluster_membership,
        },
        "6_cross_partition_near_duplicate_pairs": {
            "count": len(cross_partition_pairs),
            "pairs": cross_partition_pairs,
        },
        "7_removed_images": [
            {"path": path, "reason": "byte-identical (SHA-256) duplicate of the "
                                    "lexicographically first member of its group"}
            for path in sorted(dropped_set)
        ],
        "9_script_and_configuration": {
            "script": "scripts/audit_near_duplicates.py",
            "mirrors": "scripts/build_split_manifest.py (same functions, same policy)",
            "functions": [
                "paveguard.dataset_audit.audit_dataset",
                "paveguard.dataset_audit.cluster_scenes",
                "paveguard.dataset_audit.confirm_clusters_with_ncc",
                "paveguard.dataset_audit.normalised_cross_correlation",
                "paveguard.dataset_audit._near_duplicate_pairs",
                "paveguard.splits.scrub_exact_duplicates",
            ],
            "thresholds": policy_out,
        },
        "8_final_split_membership": {
            "partition_counts": partition_counts,
            "per_subset": {
                partition: dict(counts)
                for partition, counts in subset_by_partition.items()
            },
            "total": sum(partition_counts.values()),
            "manifest": "reports/research/split-manifest.json",
            "manifest_sha256": sha256_of_file(args.manifest),
            "note": (
                "Full per-image membership lives in split-manifest.json "
                "(train/val/test/held_out path lists); this audit maps every "
                "cluster member onto those lists."
            ),
        },
        "10_reproducibility": {},
    }

    print("[6/6] Writing outputs...")
    evidence["10_reproducibility"] = {
        "command": (
            "python scripts/audit_near_duplicates.py "
            "--root data/raw/RDD2022 "
            "--manifest reports/research/split-manifest.json"
        ),
        "requirements": "repository venv with tensorflow/opencv/numpy installed",
        "inputs": {
            "dataset_root": evidence["dataset_root"],
            "split_manifest_sha256": evidence["8_final_split_membership"]["manifest_sha256"],
        },
        "outputs": [
            "reports/research/near-duplicate-audit.json",
            "reports/research/near-duplicate-audit.md",
        ],
        "output_hashes_note": (
            "SHA-256 of the JSON output is recorded in near-duplicate-audit.md "
            "(a file cannot contain its own hash). Re-running the command "
            "re-hashes every image and recomputes all counts; identical "
            "inputs give identical outputs apart from generated_utc."
        ),
    }
    args.out_json.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    json_sha = sha256_of_file(args.out_json)

    # --- human-readable summary ------------------------------------------
    contamination = evidence["6_cross_partition_near_duplicate_pairs"]["count"]
    verdict = (
        "**No cross-partition near-duplicate contamination detected.** Every "
        "NCC-confirmed near-duplicate cluster is confined to a single "
        "partition (train / validation / in-country test / held-out Czech)."
        if contamination == 0
        else f"**WARNING: {contamination} cross-partition near-duplicate pair(s) "
             "detected — inspect the JSON evidence and the affected samples "
             "before trusting the split.**"
    )

    membership_lines = [
        "| Cluster | Size | Partitions | Members (first 12; full list in JSON) |",
        "| --- | ---: | --- | --- |",
    ]
    for entry in sorted(
        cluster_membership, key=lambda item: (-item["size"], item["cluster"])
    ):
        shown = entry["members"][:12]
        members = "<br>".join(shown)
        if len(entry["members"]) > len(shown):
            members += f"<br>… +{len(entry['members']) - len(shown)} more"
        membership_lines.append(
            f"| `{entry['cluster']}` | {entry['size']} | "
            f"{', '.join(entry['partitions'])} | {members} |"
        )
    if len(membership_lines) == 2:
        membership_lines.append("| — | 0 | — | no multi-member clusters |")

    md = f"""# PaveGuard — near-duplicate / data-leakage audit

**Generated:** {evidence['generated_utc']} · **Script:** `scripts/audit_near_duplicates.py` ·
**Status:** {'LEAKAGE CHECK PASSED' if contamination == 0 else 'CONTAMINATION DETECTED'}

{verdict}

This audit re-derives the leakage evidence from the extracted image corpus
using the *same* functions and thresholds as the committed split builder
(`scripts/build_split_manifest.py`). It does not modify the split or any
experiment result.

## Evidence

| # | Required evidence | Result |
| ---: | --- | --- |
| 1 | Total images examined | **{total_images:,}** images (SHA-256 + 16x16 aHash computed for each) |
| 2 | Exact SHA-256 duplicate count | **{len(exact_groups)}** duplicate group(s); **{len(dropped_set)}** image dropped: `{', '.join(sorted(dropped_set)) or 'none'}` |
| 3 | Perceptual-hash candidate pairs | **{len(candidate_pairs):,}** pairs (16x16 average-hash / aHash, Hamming <= {policy['phash_cluster_threshold']}, within sub-dataset) |
| 4 | NCC-verified near-duplicate pairs | **{len(verified_pairs):,}** pairs at 64x64 grayscale NCC >= {ncc_threshold} ({len(rejected_pairs):,} candidate pairs rejected by pixel confirmation) |
| 5 | Cluster count and membership | **{len(pre_multi)}** multi-member cluster(s) before NCC confirmation, **{len(post_multi)}** after ({len(post_groups):,} total groups incl. singletons) — full membership in the JSON |
| 6 | Cross-partition near-duplicate pairs | **{len(cross_partition_pairs)}** |
| 7 | Removed image IDs and reasons | `{', '.join(sorted(dropped_set)) or 'none'}` — byte-identical (SHA-256) duplicate |
| 8 | Final split membership | train {partition_counts['train']:,} · val {partition_counts['val']:,} · test {partition_counts['test']:,} · held-out {partition_counts['held_out']:,} = {sum(partition_counts.values()):,} (per-image lists in `split-manifest.json`, SHA-256 `{evidence['8_final_split_membership']['manifest_sha256'][:16]}…`) |
| 9 | Script / configuration | `scripts/audit_near_duplicates.py`; thresholds from the committed split policy: aHash Hamming <= {policy['phash_cluster_threshold']}, min cluster size {policy['min_cluster_size']}, NCC >= {ncc_threshold} (64x64), held-out `{policy['held_out_country']}`, seed {policy['seed']} |
| 10 | Output hashes | `near-duplicate-audit.json` SHA-256 `{json_sha}` |

## Confirmed near-duplicate clusters (after NCC confirmation)

{chr(10).join(membership_lines)}

## Method (matches the committed split builder)

1. **Audit** — every image is read once: SHA-256 digest, dimensions and a
   16x16 **average-hash (aHash)** 256-bit perceptual fingerprint
   (`paveguard.dataset_audit.audit_dataset`, `hash_images=True`).
2. **Exact-duplicate scrub** — byte-identical files (same SHA-256) keep only
   the lexicographically first path; the rest are dropped before splitting
   (`paveguard.splits.scrub_exact_duplicates`).
3. **Candidate generation** — within each sub-dataset, pairs whose aHash
   Hamming distance is <= {policy['phash_cluster_threshold']} are candidate
   same-scene pairs; single-linkage clustering groups them
   (`paveguard.dataset_audit.cluster_scenes`).
4. **Pixel confirmation** — every candidate pair is compared on actual
   pixels via 64x64 grayscale normalised cross-correlation; only pairs with
   NCC >= {ncc_threshold} are accepted
   (`paveguard.dataset_audit.confirm_clusters_with_ncc` +
   `normalised_cross_correlation`).
5. **Split check** — every confirmed cluster member is mapped onto its
   committed partition (train / val / test / held-out) and any cluster
   spanning partitions would be reported above as contamination.

## Honest limitations

* The perceptual-hash step is a **candidate generator**; RDD2022 ships no
  sequence or video identifiers, so scene grouping is *reconstructed*, not
  observed. Near-duplicates whose aHash distance exceeds
  {policy['phash_cluster_threshold']} would be missed by this audit (they
  would also have been missed by the split builder, so the audit is
  consistent with the split it verifies).
* NCC confirmation compares members against the cluster representative;
  the audit additionally recomputes NCC for **every** candidate pair
  pairwise, which is stricter than the split builder itself.
* The audit covers the **downloaded corpus** (five of seven official
  sub-datasets; Japan and Norway were not downloaded), not the full 47,420
  image release.
* Passing this audit means no *detected* near-duplicate crosses the
  partitions; it is not a proof that the dataset is leakage-free.

## Reproduce

```bash
python scripts/audit_near_duplicates.py \\
    --root data/raw/RDD2022 \\
    --manifest reports/research/split-manifest.json
```

Outputs: `reports/research/near-duplicate-audit.json` and this file.
"""
    args.out_md.write_text(md, encoding="utf-8")
    print(f"Wrote {args.out_json} (sha256 {json_sha})")
    print(f"Wrote {args.out_md}")
    print(f"Cross-partition contamination pairs: {len(cross_partition_pairs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
