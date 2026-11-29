#!/usr/bin/env python3
"""Check every number in the manuscript against the number bank (stdlib only).

The reproduction runner checks the article and supplement in the build copy.
Default files: main_7.tex, main_7_supplement.tex, sections/*.tex, appendices/*.tex.

Convention (see the header of main.tex): a number in the text is followed, on the same source line, by a
comment whose tokens name its source, in the order the numbers appear:
    <ID>            a row of ../handoff/number_bank.csv (or ../handoff/number_bank_additions.csv);
                    the printed text must contain the row's `display` string exactly (and its `display_ci`
                    if an interval is printed right after it)
    cfg:<v>@<src>   design constant from the config / preregistration / decision log, not (yet) in the bank
    ver:<v>         software or hardware version string
    date:<v>        calendar date (underscores stand for spaces)
    formula:<v>     constant inside a formula
    ref:<v>         a number that is part of a name or reference (e.g. "Amendment 1", "entry 36")
A bank display in scientific notation (5.2e+08) may be printed as LaTeX, 5.2\\times10^{8}: same mantissa digits and
the same integer exponent, no numeric tolerance.
Checks: (0) no withdrawn bank row is cited (handoff/number_bank_errata.md); (1) bank IDs exist and their display
strings are printed exactly, in order; (2) every other tagged
value is present; (3) no number in the text is left without a tag; (4) every \\cite key is in manuscript/references.bib;
(5) every \\input, \\includegraphics, \\bibliography and \\bibliographystyle file exists.
Writes build/number_check.md and build/number_check.csv; exit code 1 if any check fails.
"""
from __future__ import annotations

import csv
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPRODUCE = os.path.dirname(HERE)
REPO = os.path.dirname(REPRODUCE)
MS = os.path.join(REPRODUCE, "paper")
BANK = os.path.join(REPO, "handoff", "number_bank.csv")
ADDITIONS = [
    os.path.join(REPO, "handoff", "number_bank_additions.csv"),
    os.path.join(REPO, "audit", "number_bank_phase3_addendum.csv"),
    os.path.join(REPRODUCE, "reference", "banks", "number_bank_phase10_m4_addendum.csv"),
    os.path.join(REPRODUCE, "reference", "banks", "number_bank_phase10_diagnostics_addendum.csv"),
    os.path.join(REPRODUCE, "reference", "banks", "number_bank_magic_prior.csv"),
]
BIB = os.path.join(MS, "references.bib")                 # the bibliography main.tex uses
GRAPHICS = [os.path.join(MS, "figures"), os.path.join(REPO, "handoff", "figures")]

TAG_TYPES = ("cfg", "ver", "date", "formula", "ref")
NUM_RE = re.compile(r"(?<![\w.#])[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:e[+-]\d+)?(?![\w]|\.\d)")
# LaTeX scientific notation, e.g. 5.2\times10^{8} or 5.2 \times 10^{-5} (after norm(), which puts a space after \times)
SCI_TEX = re.compile(r"(?<![\w.])([+-]?\d+(?:\.\d+)?)\s*\\(?:times|cdot)\s*10\s*\^\s*(?:\{\s*([+-]?)\s*(\d+)\s*\}|(\d))")
WORD_NUMS = re.compile(r"\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|hundred|thousand)\b", re.I)
# bank rows found to be wrong (handoff/number_bank_errata.md): citing one in the manuscript is an error
WITHDRAWN = re.compile(r"^T1\.cost\.hours\.")
ID_LIKE = re.compile(r"^(DES|T1|M[1-5]|O1|R[2-6]|R3S\d+|R5K\d|PH|PHX|HL|A1|TC4)\.[\w.\-\[\]+]+$")


def load_bank():
    bank = {}
    for path in (BANK, *ADDITIONS):
        if os.path.exists(path):
            with open(path, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    bank[r["id"]] = r
    return bank


def split_comment(line: str):
    """Text before the first unescaped %, and the comment after it."""
    i = 0
    while True:
        j = line.find("%", i)
        if j < 0:
            return line, ""
        k, bs = j - 1, 0
        while k >= 0 and line[k] == "\\":
            bs += 1
            k -= 1
        if bs % 2 == 0:
            return line[:j], line[j + 1:]
        i = j + 1


def norm(s: str) -> str:
    s = s.replace("{,}", ",").replace("\\%", "%")
    s = re.sub(r"\\[,;!: ]", "", s)
    s = s.replace("~", " ").replace("$", "")
    s = re.sub(r"(\\[a-zA-Z]+)(\d)", r"\1 \2", s)       # \le16 -> \le 16
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s+%", "%", s)
    s = re.sub(r",\s+", ",", s)
    s = SCI_TEX.sub(sci_canonical, s)
    return s


def sci_canonical(m: re.Match) -> str:
    """Rewrite LaTeX scientific notation in the bank's form: 5.2\\times10^{8} -> 5.2e+08, 3\\times10^{-5} -> 3e-05.
    The mantissa is kept digit for digit and the exponent must be the same integer, so the match stays exact
    (5.20\\times10^{8} does not match 5.2e+08); no numeric tolerance."""
    mant, sign, exp = m.group(1), m.group(2) or "", m.group(3) or m.group(4)
    return f"{mant}e{'-' if sign == '-' else '+'}{int(exp):02d}"


def num_pattern(v: str) -> re.Pattern:
    return re.compile(r"(?<![\w.])" + re.escape(v) + r"(?![\w]|\.\d)")


def strip_groups(s: str, starts=("_", "^")) -> str:
    """Blank out sub/superscripts: _{...} (balanced), _x, ^{...}, ^x."""
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c in starts and i + 1 < len(s) and not (i > 0 and s[i - 1] == "\\"):
            if s[i + 1] == "{":
                depth, j = 0, i + 1
                while j < len(s):
                    if s[j] == "{":
                        depth += 1
                    elif s[j] == "}":
                        depth -= 1
                        if depth == 0:
                            break
                    j += 1
                out.append(" " * (j - i + 1))
                i = j + 1
                continue
            if s[i + 1] == "\\":
                m = re.match(r"\\[a-zA-Z]+", s[i + 1:])
                n = 1 + (len(m.group(0)) if m else 1)
                out.append(" " * n)
                i += n
                continue
            out.append("  ")
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


CMD_ARGS = re.compile(r"\\(ref|eqref|label|cite[a-z]*|input|include|includegraphics|bibliography|bibliographystyle|"
                      r"url|href|graphicspath|documentclass|usepackage|begin|end|hspace|vspace|setlength|"
                      r"multicolumn|cmidrule|newcommand|renewcommand|newcolumntype|setcounter|InputIfFileExists)\*?(?:\s*(?:\[[^\]]*\]|\{(?:[^{}]|\{[^{}]*\})*\}))*"
                      r"|\\pdfoutput=\d+")


def residual_numbers(text: str):
    t = CMD_ARGS.sub(" ", text)
    t = re.sub(r"\\\\(\[[^\]]*\])?", " ", t)
    t = strip_groups(t)
    return [m.group(0) for m in NUM_RE.finditer(t)]


def main(argv):
    os.chdir(MS)
    files = argv or (["main_7.tex", "main_7_supplement.tex"] + sorted(glob.glob("sections/*.tex"))
                     + sorted(glob.glob("appendices/*.tex")))
    bank = load_bank()
    bib = open(BIB, encoding="utf-8").read()
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    rows, problems, other_tags, words = [], [], [], []
    cites, inputs = [], []

    for path in files:
        for ln, raw in enumerate(open(path, encoding="utf-8").read().splitlines(), 1):
            text, comment = split_comment(raw)
            # file references and citations (checked on the text part)
            for m in re.finditer(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", text):
                cites += [(path, ln, k.strip()) for k in m.group(1).split(",") if k.strip()]
            for m in re.finditer(r"\\(input|include|InputIfFileExists|includegraphics|bibliography|bibliographystyle)(?:\[[^\]]*\])?\{([^}]*)\}", text):
                inputs.append((path, ln, m.group(1), m.group(2)))
            if not text.strip():
                continue
            t = strip_groups(norm(text))
            consumed = [False] * len(t)
            pos = 0
            tokens = comment.split()

            def take(start, end):
                for q in range(start, end):
                    consumed[q] = True

            def find(pattern, literal=False):
                nonlocal pos
                for base in (pos, 0):
                    it = (re.finditer(re.escape(pattern), t) if literal else pattern.finditer(t))
                    for m in it:
                        if m.start() >= base and not any(consumed[m.start():m.end()]):
                            return m, base == 0 and pos > 0
                return None, False

            for tok in tokens:
                if WITHDRAWN.match(tok):
                    problems.append(f"{path}:{ln}: {tok}: withdrawn bank row, see handoff/number_bank_errata.md")
                    rows.append({"file": path, "line": ln, "printed": "", "id": tok, "label": "",
                                 "bank_display": "", "result": "WITHDRAWN (handoff/number_bank_errata.md)"})
                    continue
                if tok in bank:
                    r = bank[tok]
                    disp = norm(r["display"].strip())
                    m, out_of_order = find(num_pattern(disp))
                    status = "match"
                    printed = ""
                    if m is None:
                        status = "MISMATCH: display string not found in the text"
                        problems.append(f"{path}:{ln}: {tok}: display '{r['display']}' not printed")
                    else:
                        printed = t[m.start():m.end()]
                        before = t[max(0, m.start() - 2):m.start()]
                        if not re.match(r"[+-]", disp) and before and before[-1] in "+-" and before != "--":
                            status = "MISMATCH: sign printed but not in the bank display"
                            problems.append(f"{path}:{ln}: {tok}: sign before '{disp}'")
                        take(m.start(), m.end())
                        pos = m.end()
                        rest = t[m.end():]
                        mci = re.match(r"\s*(\[[^\]]*\])", rest)
                        bank_ci = norm(r.get("display_ci", "").strip())
                        if mci:
                            printed += " " + mci.group(1)
                            if norm(mci.group(1)) != bank_ci:
                                status = f"MISMATCH: interval {mci.group(1)} vs bank {r.get('display_ci','')}"
                                problems.append(f"{path}:{ln}: {tok}: interval differs")
                            s0 = m.end() + mci.start(1)
                            take(s0, s0 + len(mci.group(1)))
                            pos = s0 + len(mci.group(1))
                        if out_of_order and status == "match":
                            status = "match (ID listed out of text order)"
                    rows.append({"file": path, "line": ln, "printed": printed, "id": tok, "label": r["label"],
                                 "bank_display": (r["display"] + (" " + r["display_ci"] if r.get("display_ci") else "")).strip(),
                                 "result": status})
                elif ":" in tok and tok.split(":", 1)[0] in TAG_TYPES:
                    kind, val = tok.split(":", 1)
                    src = ""
                    if kind == "cfg" and "@" in val:
                        val, src = val.split("@", 1)
                    val_n = norm(val.replace("_", " "))
                    if kind in ("ver", "date"):
                        m, _ = find(val_n, literal=True)
                    else:
                        m, _ = find(num_pattern(val_n.lstrip("+") if kind in ("formula", "cfg") and re.match(r"^[+-]\d", val_n) else val_n))
                        if m is None and kind in ("formula", "cfg"):
                            m, _ = find(num_pattern(val_n.lstrip("+-")))
                    ok = m is not None
                    if ok:
                        take(m.start(), m.end())
                        pos = m.end()
                    else:
                        problems.append(f"{path}:{ln}: {tok}: value not found in the text")
                    other_tags.append({"file": path, "line": ln, "kind": kind, "value": val, "source": src,
                                       "found": "yes" if ok else "NO"})
                elif ID_LIKE.match(tok):
                    problems.append(f"{path}:{ln}: unknown bank ID {tok}")
                    rows.append({"file": path, "line": ln, "printed": "", "id": tok, "label": "",
                                 "bank_display": "", "result": "UNKNOWN ID"})
            # residual (untagged) numbers
            resid = "".join(" " if consumed[q] else t[q] for q in range(len(t)))
            for n in residual_numbers(resid):
                problems.append(f"{path}:{ln}: untagged number '{n}'")
            for w in WORD_NUMS.findall(re.sub(r"\\[a-zA-Z]+", " ", text)):
                words.append((path, ln, w))

    # citations and files
    for path, ln, k in cites:
        if k not in bib_keys:
            problems.append(f"{path}:{ln}: \\cite key '{k}' not in references.bib")
    for path, ln, kind, arg in inputs:
        if kind in ("input", "include", "InputIfFileExists"):
            cand = [arg if arg.endswith(".tex") else arg + ".tex"]
        elif kind == "bibliography":
            cand = [a.strip() + ".bib" for a in arg.split(",")]
        elif kind == "bibliographystyle":
            cand = [arg + ".bst"]
        else:
            exts = ["", ".pdf", ".png", ".jpg"]
            cand = [os.path.join(g, arg + e) for g in [""] + GRAPHICS for e in exts]
        if not any(os.path.exists(c) for c in cand):
            problems.append(f"{path}:{ln}: \\{kind}{{{arg}}}: file not found")

    os.makedirs("build", exist_ok=True)
    with open("build/number_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "line", "printed", "id", "label", "bank_display", "result"])
        w.writeheader()
        w.writerows(rows)
    n_match = sum(r["result"].startswith("match") for r in rows)
    lines = ["# Number check", "",
             f"Bank: {os.path.relpath(BANK, REPO)} ({len(bank)} rows incl. additions)", "",
             "| file:line | printed | ID | label | bank display | result |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['file']}:{r['line']} | {r['printed']} | {r['id']} | {r['label']} | {r['bank_display']} | {r['result']} |"
              for r in rows]
    lines += ["", "## Other tagged values (not bank rows)", "", "| file:line | kind | value | source | found |",
              "|---|---|---|---|---|"]
    lines += [f"| {o['file']}:{o['line']} | {o['kind']} | {o['value']} | {o['source']} | {o['found']} |" for o in other_tags]
    lines += ["", "## Spelled-out numbers (for review)", ""] + [f"- {p}:{l}: {w}" for p, l, w in words]
    lines += ["", "## Problems", ""] + ([f"- {p}" for p in problems] or ["none"])
    summary = (f"bank-ID tokens: {len(rows)}; matched: {n_match}; other tags: {len(other_tags)} "
               f"(cfg {sum(o['kind']=='cfg' for o in other_tags)}, formula {sum(o['kind']=='formula' for o in other_tags)}, "
               f"ver {sum(o['kind']=='ver' for o in other_tags)}, date {sum(o['kind']=='date' for o in other_tags)}, "
               f"ref {sum(o['kind']=='ref' for o in other_tags)}); citations: {len(cites)} "
               f"({len(set(k for _,_,k in cites))} keys); file references: {len(inputs)}; problems: {len(problems)}")
    lines += ["", "## Summary", "", summary]
    open("build/number_check.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(summary)
    for p in problems:
        print("PROBLEM", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
