"""Generate the ANTLR Python parser from the checked-in grammar."""

import subprocess
from pathlib import Path

from antlerinator.download import download


def main() -> None:
    project_dir = Path(__file__).resolve().parents[1] / "project"
    output_dir = project_dir / "generated"
    output_dir.mkdir(exist_ok=True)
    antlr_jar = download(lazy=True)
    subprocess.run(
        [
            "java",
            "-jar",
            str(antlr_jar),
            "-Dlanguage=Python3",
            "-o",
            str(output_dir),
            "GraphQuery.g4",
        ],
        cwd=project_dir,
        check=True,
    )


if __name__ == "__main__":
    main()
