"""Build a portable Windows x64 archive from locked wheels and uv's standalone CPython."""

import argparse
import subprocess
import tempfile
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "cpython-3.12.16-windows-x86_64-none"


def package(output, runtime, site):
    with ZipFile(output, "w", ZIP_DEFLATED, compresslevel=3) as z:

        def add(source, target):
            for path in sorted(source.rglob("*")):
                rel = path.relative_to(source)
                if path.is_file() and "__pycache__" not in rel.parts and rel.parts[0] != "bin":
                    z.write(path, f"QuantLab/{target}/{rel.as_posix()}")

        # The application loads from src, but importlib.metadata still needs its distribution.
        project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
        name, version = project["name"], project["version"]
        dist = name.replace("-", "_")
        z.writestr(
            f"QuantLab/runtime/Lib/site-packages/{dist}-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        )
        add(runtime, "runtime")
        add(site, "runtime/Lib/site-packages")
        for folder in ("src/quantlab", "web_quant/backend", "web_quant/frontend/dist", "configs"):
            add(ROOT / folder, folder)
        for name in (
            "pyproject.toml",
            "web_quant/__init__.py",
            "web_quant/start.py",
            "web_quant/open_web.ps1",
            "web_quant/open_web.cmd",
        ):
            z.write(ROOT / name, "QuantLab/" + name)
        for cmd, workspace in [("Start", "workspace"), ("TryDemo", "demo-workspace")]:
            z.writestr(
                f"QuantLab/{cmd}.cmd",
                f'@echo off\r\nsetlocal\r\nset "QUANTLAB_WORKSPACE=%~dp0{workspace}"\r\ncall "%~dp0web_quant\\open_web.cmd"\r\n',
            )
        z.writestr(
            "QuantLab/使用说明.txt",
            "请完整解压到可写目录，双击 Start.cmd。首次点击创建示例并开始回测，无需联网或密钥。若旧数据无法打开，请关闭本包服务后用 TryDemo.cmd 进入独立示例目录，保留原数据。合成行情仅供测试。".encode(
                "utf-8-sig"
            ),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)

        def run(*args):
            subprocess.run(args, cwd=ROOT, check=True)

        run("npm", "--prefix", "web_quant/frontend", "ci")
        run("npm", "--prefix", "web_quant/frontend", "run", "build")
        run("uv", "python", "install", PYTHON, "--install-dir", base, "--no-bin")
        req = base / "requirements.txt"
        run(
            "uv",
            "export",
            "--locked",
            "--no-dev",
            "--extra",
            "web",
            "--no-emit-project",
            "--no-header",
            "-o",
            req,
        )
        run(
            "uv",
            "pip",
            "install",
            "--python-platform",
            "windows",
            "--python-version",
            "3.12",
            "--target",
            base / "site",
            "--only-binary",
            ":all:",
            "--require-hashes",
            "-r",
            req,
        )
        package(args.output, base / PYTHON, base / "site")


if __name__ == "__main__":
    main()
