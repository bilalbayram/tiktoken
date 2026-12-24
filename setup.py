import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _find_blood_bin() -> str:
    env_bin = os.environ.get("BLOOD_BIN")
    if env_bin:
        return env_bin
    found = shutil.which("blood")
    if found:
        return found
    candidate = Path.home() / ".blood" / "bin" / "blood"
    if candidate.is_file():
        return str(candidate)
    raise RuntimeError(
        "Blood compiler not found. Install Blood (https://github.com/anomalyco/blood) "
        "and ensure `blood` is on PATH or set BLOOD_BIN."
    )


class BloodBuildExt(build_ext):
    def build_extension(self, ext: Extension) -> None:
        if ext.name == "tiktoken._tiktoken":
            blood_bin = _find_blood_bin()
            build_dir = Path(self.build_temp).resolve()
            build_dir.mkdir(parents=True, exist_ok=True)
            static_lib = build_dir / "libbtik.a"
            header = build_dir / "btik.h"

            cmd = [
                blood_bin,
                "build",
                "tiktoken_cabi",
                "--emit",
                "staticlib",
                "--emit-header",
                str(header),
                "-o",
                str(static_lib),
            ]
            target = os.environ.get("BLOOD_TARGET")
            if target:
                cmd.extend(["--target", target])

            env = os.environ.copy()
            env["PATH"] = f"{Path(blood_bin).parent}:{env.get('PATH', '')}"
            subprocess.check_call(cmd, env=env)

            ext.include_dirs = list(ext.include_dirs) + [str(build_dir)]
            ext.extra_objects = list(ext.extra_objects) + [str(static_lib)]

        super().build_extension(ext)


extra_link_args: list[str] = []
if sys.platform.startswith("linux"):
    extra_link_args.extend(["-lpthread", "-lm", "-ldl"])

setup(
    name="tiktoken",
    ext_modules=[
        Extension(
            "tiktoken._tiktoken",
            sources=["c_ext/tiktoken_py.c"],
            extra_compile_args=["-O3", "-std=c11", "-Wall", "-Wextra"],
            extra_link_args=extra_link_args,
        )
    ],
    cmdclass={"build_ext": BloodBuildExt},
    package_data={"tiktoken": ["py.typed"]},
    packages=["tiktoken", "tiktoken_ext"],
    zip_safe=False,
)
