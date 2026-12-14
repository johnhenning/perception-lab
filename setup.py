from glob import glob

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(
    ext_modules=[
        Pybind11Extension(
            "perception_lab.native",
            ["src/bindings.cpp"],
            include_dirs=["include"],
            depends=sorted(glob("include/perception_lab/*.hpp")),
            cxx_std=20,
            extra_compile_args=["-ffp-contract=off"],
        )
    ]
)
