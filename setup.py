from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as readme_file:
    readme = readme_file.read()

requirements = []
with open("requirements.txt", "r", encoding="utf-8") as reqs_file:
    for line in reqs_file:
        line = line.strip()
        if line and not line.startswith("#"):
            requirements.append(line)


setup(
    name="pyofn",
    version="0.2.0",
    author="Adam Marszałek",
    author_email="amarszalek@pk.edu.pl",
    description="Python package for Ordered Fuzzy Numbers",
    long_description=readme,
    long_description_content_type="text/markdown",
    url="https://github.com/amarszalek/pyofn",
    packages=find_packages(exclude=["tests", "tests.*"]),
    python_requires=">=3.11",
    install_requires=requirements,
    extras_require={
        "vae": ["tensorflow>=2.15"],
        "garch": ["joblib>=1.3"],
        "test": ["pytest>=7", "arch>=6"],
    },
    classifiers=[
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "License :: OSI Approved :: Apache Software License",
    ],
)