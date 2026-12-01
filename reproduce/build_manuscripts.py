"""Rebuild the final QMI and original-layout PDFs from the editable sources."""

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
QMI = "main_8.5_QMI"
ORIGINAL = "main_8.5"
SUPPLEMENT = "main_8.5_supplement"
ONLINE_RESOURCE = "ESM_1"
BEGIN_LABELS = "% BEGIN ONLINE RESOURCE LABELS"
END_LABELS = "% END ONLINE RESOURCE LABELS"


def run_tex(directory, command):
    result = subprocess.run(
        command, cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    if result.returncode:
        details = result.stdout.decode(errors="replace")
        raise RuntimeError(f"{' '.join(command)} failed in {directory}\n{details}")


def typeset(directory, job, bibliography=False):
    latex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-file-line-error", f"{job}.tex"]
    if bibliography:
        run_tex(directory, latex)
        run_tex(directory, ["bibtex", job])
    for _ in range(2):
        run_tex(directory, latex)


def labels_from(aux):
    for line in aux.read_text(encoding="utf-8").splitlines():
        if line.startswith(r"\newlabel{"):
            yield line


def export_labels(aux, destination):
    destination.write_text("\n".join(labels_from(aux)) + "\n", encoding="utf-8")


def refresh_online_resource_labels(source, aux):
    text = source.read_text(encoding="utf-8")
    before, remainder = text.split(BEGIN_LABELS, 1)
    _, after = remainder.split(END_LABELS, 1)
    targets = set(re.findall(r"\\(?:ref|pageref)\s*\{ext-([^}]+)\}", before + after))
    definitions = {}
    for label in labels_from(aux):
        match = re.fullmatch(r"\\newlabel\{([^}]+)\}\{(.*)\{\}\}", label)
        if match and match[1] in targets:
            definitions[match[1]] = rf"\newlabel{{ext-{match[1]}}}{{{match[2]}{{ESM_1.pdf}}}}"
    if targets != definitions.keys():
        raise ValueError(f"Missing supplement labels: {', '.join(sorted(targets - definitions.keys()))}")
    labels = "\n".join(definitions.values())
    source.write_text(f"{before}{BEGIN_LABELS}\n{labels}\n{END_LABELS}{after}", encoding="utf-8")


def check_log(directory, job):
    log = (directory / f"{job}.log").read_text(encoding="utf-8", errors="replace")
    issues = re.compile(
        r"overfull|undefined references?|undefined citations?|is undefined on input|"
        r"missing character:|duplicate destination|multiply defined|float too large|"
        r"rerun to get cross-references right", re.IGNORECASE
    )
    bad_lines = [line for line in log.splitlines() if issues.search(line)]
    if bad_lines:
        raise RuntimeError(f"Unresolved LaTeX warnings for {job}:\n" + "\n".join(bad_lines))


def build(output):
    with tempfile.TemporaryDirectory(prefix="qlow-build-manuscripts-") as temporary:
        work = Path(temporary)
        qmi = work / "qmi"
        original = work / "original"
        supplement = work / "supplement"
        shutil.copytree(ROOT / "manuscript/qmi/source", qmi)
        shutil.copytree(ROOT / "manuscript/original-layout/source", original)
        shutil.copytree(ROOT / "manuscript/supplement-source", supplement)

        typeset(qmi, QMI, bibliography=True)
        typeset(original, ORIGINAL, bibliography=True)
        export_labels(qmi / f"{QMI}.aux", supplement / "qmi-main-labels.aux")
        export_labels(original / f"{ORIGINAL}.aux", supplement / "original-main-labels.aux")

        typeset(supplement, ONLINE_RESOURCE, bibliography=True)
        typeset(supplement, SUPPLEMENT, bibliography=True)
        refresh_online_resource_labels(qmi / f"{QMI}.tex", supplement / f"{ONLINE_RESOURCE}.aux")
        export_labels(supplement / f"{SUPPLEMENT}.aux", original / "supplement-labels.aux")
        typeset(qmi, QMI)
        typeset(original, ORIGINAL)

        files = (
            (qmi, QMI, "qmi"),
            (supplement, ONLINE_RESOURCE, "qmi"),
            (original, ORIGINAL, "original-layout"),
            (supplement, SUPPLEMENT, "original-layout"),
        )
        for directory, job, _ in files:
            check_log(directory, job)
        for directory, job, edition in files:
            destination = output / edition / f"{job}.pdf"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(directory / f"{job}.pdf", destination)
            print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduction-output/manuscripts")
    args = parser.parse_args()
    for tool in ("pdflatex", "bibtex"):
        if not shutil.which(tool):
            parser.error(f"Install TeX Live with {tool} on PATH")
    build(args.output.resolve())


if __name__ == "__main__":
    main()
