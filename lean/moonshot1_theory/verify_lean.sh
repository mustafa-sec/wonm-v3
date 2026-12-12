#!/usr/bin/env bash
# Independent audit harness for Moonshot1Theory (Pure Lean 4.36.0, Init-only).
# Verifies zero forbidden tokens, pinned Lean 4.36.0 toolchain, `lake build`,
# `lake env leanchecker -v Moonshot1Theory`, and `#print axioms` across EVERY
# declaration in all 6 compiled modules.
set -euo pipefail
cd -- "$(dirname -- "$0")"

case "$#:$*" in
  0:) ;;
  1:--clean)
    had_manifest=0
    if [[ -e lake-manifest.json || -L lake-manifest.json ]]; then had_manifest=1; fi
    cleanup() {
      rm -rf -- .lake
      if [[ "$had_manifest" == 0 ]]; then rm -f -- lake-manifest.json; fi
    }
    trap cleanup EXIT
    ;;
  *) echo "Usage: $0 [--clean]" >&2; exit 2 ;;
esac

python3 -u - <<'PY'
from collections import Counter
import hashlib
from pathlib import Path
import re
import subprocess
import sys

ROOT_MODULE = "Moonshot1Theory"
SUBMODULES = [
    "Moonshot1Theory.LinAlg",
    "Moonshot1Theory.WonmSubspace",
    "Moonshot1Theory.PrePatchSelection",
    "Moonshot1Theory.HardNegativePreference",
    "Moonshot1Theory.Witness",
    "Moonshot1Theory",
]

SOURCE_FILES = [
    Path("Moonshot1Theory/LinAlg.lean"),
    Path("Moonshot1Theory/WonmSubspace.lean"),
    Path("Moonshot1Theory/PrePatchSelection.lean"),
    Path("Moonshot1Theory/HardNegativePreference.lean"),
    Path("Moonshot1Theory/Witness.lean"),
    Path("Moonshot1Theory.lean"),
]

# Pinned contract for the 40 exported core theorems and witnesses.
ROWS = [
    ("LinAlg",
     "orthCompProj_annihilates_span orthCompProj_idempotent frobNormSq_pythagoras_orthComp "
     "frobNormSq_orthComp_le frobNormSq_orthComp_lt",
     "propext Classical.choice Quot.sound"),
    ("WonmSubspace",
     "emaMerge_eq_anchor_add_scaled round_zero_first_order_drift "
     "multiRound_calibration_exact_preservation multiRound_prior_round_exact_preservation "
     "multiRound_simultaneous_subspace_preservation ema_frob_drift_exact "
     "ema_frob_drift_contraction ema_frob_drift_strict_contraction "
     "wonm_round_frob_contraction wonm_round_frob_strict_contraction iterEma_frob_drift_exact",
     "propext Classical.choice Quot.sound"),
    ("PrePatchSelection",
     "calibrated_zero_false_penalty calibratedAccept_iff_behaviorPreserving "
     "calibrated_beats_any_invalid_candidate uncalibrated_false_penalty_and_rejection "
     "calibrated_weak_dominance",
     "propext Quot.sound"),
    ("PrePatchSelection",
     "calibrated_tournament_never_inverts uncalibrated_ranking_inversion_cured "
     "calibrated_no_task_regression calibrated_strict_cohort_dominance",
     "propext Classical.choice Quot.sound"),
    ("HardNegativePreference",
     "hardMargin_eq_ref_add_gain hard_negative_tighter_than_degenerate "
     "optDelta_global_maximizer optDelta_hardMarginGain optDelta_hardMargin "
     "optDelta_klCost_exact optDelta_klCost_bounded monotonic_margin_dominance "
     "hard_strictly_dominates_degenerate optDelta_budgeted_marginGainSq "
     "equal_kl_budget_strict_dominance preference_loss_dominance_and_flip",
     "propext Classical.choice Quot.sound"),
    ("Witness",
     "wonm_multiRound_ema_witness prePatch_ranking_inversion_witness hardNegative_kl_dominance_witness",
     "propext Classical.choice Quot.sound"),
]

expected = {
    f"Moonshot1.{ns}.{name}": frozenset(axioms.split())
    for ns, names, axioms in ROWS for name in names.split()
}

AUDIT = r"""
import Lean
import Moonshot1Theory

open Lean Elab Command

run_cmd do
  let env ← getEnv
  let mods : List Name := [
    `Moonshot1Theory.LinAlg,
    `Moonshot1Theory.WonmSubspace,
    `Moonshot1Theory.PrePatchSelection,
    `Moonshot1Theory.HardNegativePreference,
    `Moonshot1Theory.Witness,
    `Moonshot1Theory
  ]
  let mut modIdxs : List Nat := []
  for m in mods do
    let some idx := env.getModuleIdx? m
      | throwError "module missing from compiled environment: {m}"
    modIdxs := idx :: modIdxs
  let names := env.constants.fold (fun acc n _ =>
    match env.getModuleIdxFor? n with
    | some idx => if modIdxs.contains idx then acc.push n else acc
    | none => acc) (#[] : Array Name)
  logInfo m!"Module declarations: {names.size}"
  for n in names.qsort Name.lt do
    let some c := env.find? n | throwError "missing declaration {n}"
    let kind ← match c with
      | .axiomInfo _ => throwError "module declares an axiom: {n}"
      | .thmInfo _ => pure "theorem"
      | .defnInfo _ => pure "definition"
      | .opaqueInfo _ => pure "opaque"
      | .inductInfo _ => pure "inductive"
      | .ctorInfo _ => pure "constructor"
      | .recInfo _ => pure "recursor"
      | .quotInfo _ => pure "quotient"
    logInfo m!"Declaration kind: {kind}"
    elabCommand (← `(#print axioms $(mkIdent n)))
"""

token = re.compile(r"""/-|--[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\\n])'|[\w']+|[^\s]""", re.S)
delimiter = re.compile(r"/-|-/")


def code_tokens(source: str):
    pos = 0
    while match := token.search(source, pos):
        item = match.group()
        pos = match.end()
        if item == "/-":
            depth = 1
            while depth:
                mark = delimiter.search(source, pos)
                if mark is None:
                    sys.exit("Unterminated Lean block comment")
                depth += 1 if mark.group() == "/-" else -1
                pos = mark.end()
        elif not item.startswith(("--", '"', "'")):
            yield item, match.start()


def main():
    forbidden = {"sorry", "admit", "axiom", "native_decide", "unsafe", "implemented_by"}
    allowed_imports = {"Init"} | set(SUBMODULES)
    all_source_theorems = 0

    for path in SOURCE_FILES:
        source = path.read_text(encoding="utf-8")
        sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
        print(f"SHA-256 {path}: {sha}")
        prev = None
        for item, offset in code_tokens(source):
            if item in forbidden:
                line = source.count("\n", 0, offset) + 1
                sys.exit(f"{path}:{line}: forbidden token {item}")
            if prev == "import":
                # Reconstruct dotted import module name from line
                line_start = source.rfind("\n", 0, offset) + 1
                line_end = source.find("\n", offset)
                imp_line = source[line_start:(len(source) if line_end == -1 else line_end)].strip()
                imp_mod = imp_line.split()[1]
                if imp_mod not in allowed_imports:
                    sys.exit(f"{path}: disallowed external import '{imp_mod}' (Init-only required)")
            if prev in {"theorem", "lemma"}:
                all_source_theorems += 1
            prev = item

    print(f"Source scan passed across {len(SOURCE_FILES)} files "
          f"({all_source_theorems} theorem declarations, zero forbidden tokens, Init-only imports).")

    version = subprocess.check_output(["lean", "--version"], text=True).strip()
    if not re.search(r"\bversion 4\.36\.0[,)]", version):
        sys.exit("Expected Lean 4.36.0, found " + version)
    print(version)

    subprocess.run(["lake", "build"], check=True)
    subprocess.run(["lake", "env", "leanchecker", "-v", ROOT_MODULE], check=True)

    run = subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        input=AUDIT,
        text=True,
        stdout=subprocess.PIPE,
    )
    if run.returncode != 0:
        print(run.stdout, end="")
        sys.exit(f"Compiled axiom audit failed with exit code {run.returncode}")

    header, _, report = run.stdout.partition("\n")
    inventory = re.fullmatch(r"Module declarations: (\d+)", header)
    if not inventory:
        sys.exit("Missing compiled module inventory: " + header)

    result = re.compile(
        r"Declaration kind: (\w+)\n'([^\n]+)' (?:does not depend on any axioms"
        r"|depends on axioms: \[([^\]]+)\])(?:\n|\Z)",
        re.S,
    )
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    seen = set()
    kinds = Counter()
    pos = 0
    while pos < len(report):
        match = result.match(report, pos)
        if not match:
            sys.exit("Unexpected Lean output: " + report[pos:].partition("\n")[0])
        pos = match.end()
        kind, name, dependencies = match.groups()
        actual = (
            frozenset(a.strip() for a in dependencies.replace("\n", " ").split(",") if a.strip())
            if dependencies
            else frozenset()
        )
        if name in seen or actual - allowed:
            sys.exit(f"Duplicate declaration or unapproved axioms on {name}: {actual}")
        if name in expected and (kind != "theorem" or actual != expected[name]):
            sys.exit(f"Pinned theorem axiom set mismatch on {name}: expected {expected[name]}, got {actual}")
        seen.add(name)
        kinds[kind] += 1

    if len(seen) != int(inventory[1]) or not expected.keys() <= seen:
        missing = sorted(expected.keys() - seen)
        sys.exit(f"Incomplete compiled declaration audit (seen={len(seen)}, expected_total={inventory[1]}, missing={missing})")

    print(
        f"Verified all {len(expected)} pinned Moonshot 1 theorems and all {len(seen)} compiled "
        f"declarations across {len(SUBMODULES)} modules ({kinds['theorem']} kernel theorems), "
        f"zero custom axioms, with independent leanchecker -v kernel replay."
    )


if __name__ == "__main__":
    main()
PY
