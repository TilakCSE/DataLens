"""Stage clean source bundles for the two DataLens Vercel projects."""

from __future__ import annotations

import argparse
import json
import shutil
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stage(output: Path) -> None:
    api = output / "datalens-titanic-api"
    site = output / "datalens"
    for path in (api, site):
        if path.exists():
            raise FileExistsError(f"Use a fresh staging directory. Already exists: {path}")

    api.mkdir(parents=True)
    shutil.copytree(ROOT / "src" / "datalens", api / "datalens", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "web_backend", api / "web_backend", ignore=shutil.ignore_patterns("__pycache__"))
    (api / "examples").mkdir()
    sample = ROOT / "examples" / "titanic_train_demo.csv"
    shutil.copyfile(sample, api / "examples" / sample.name)

    with (ROOT / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    requirements = [*project["dependencies"], *project["optional-dependencies"]["web"]]
    (api / "requirements.txt").write_text("\n".join(requirements) + "\n", encoding="utf-8")
    (api / ".python-version").write_text("3.13\n", encoding="utf-8")
    shutil.copyfile(ROOT / "web_backend" / "hosted.py", api / "app.py")
    api_config = {
        "framework": "fastapi",
        "functions": {"app.py": {"maxDuration": 30, "includeFiles": "examples/titanic_train_demo.csv"}},
    }
    (api / "vercel.json").write_text(json.dumps(api_config, indent=2) + "\n", encoding="utf-8")

    web = ROOT / "web"
    site.mkdir()
    for filename in ("package.json", "package-lock.json", "next.config.ts", "tsconfig.json", "eslint.config.mjs"):
        shutil.copyfile(web / filename, site / filename)
    for dirname in ("src", "public"):
        shutil.copytree(web / dirname, site / dirname)
    print(f"FastAPI: {api}\nNext.js: {site}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A fresh directory for staging deployable source.")
    stage(parser.parse_args().output.resolve())


if __name__ == "__main__":
    main()
