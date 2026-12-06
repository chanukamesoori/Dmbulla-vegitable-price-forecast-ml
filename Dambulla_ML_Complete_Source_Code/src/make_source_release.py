"""Package redistributable source and documentation without source data."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from .data import ROOT


def main():
    included = [ROOT / name for name in ["app.py", "README.md", "requirements.txt", ".gitignore"]]
    included += sorted((ROOT / "src").glob("*.py"))
    included += sorted((ROOT / "tests").glob("*.py"))
    included += sorted((ROOT / "reports").glob("*.md"))
    included += [ROOT / "reports/audit_evidence.json", ROOT / "reports/evaluation.json", ROOT / "reports/PRESENTATION_5_MIN.pdf"]
    included += sorted((ROOT / "reports").glob("*.png"))
    target = ROOT / "reports/dambulla_source_release.zip"
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for path in included:
            archive.write(path, path.relative_to(ROOT))
    print(target, len(included), "files")


if __name__ == "__main__": main()
