from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(
    ext_modules=[
        Pybind11Extension(
            "perception_lab.native",
            ["src/bindings.cpp"],
            include_dirs=["include"],
            cxx_std=20,
            extra_compile_args=["-ffp-contract=off"],
        )
    ]
)
