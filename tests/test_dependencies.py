"""Verify dependency consistency across requirements.txt, meta.yaml, and environment.yml."""

from os.path import dirname, isfile, join

import yaml

ROOT = dirname(dirname(__file__))
REQ_DEPENDENCIES = join(ROOT, "requirements.txt")
META_DEPENDENCIES = join(ROOT, "conda_recipe", "meta.yaml")
ENV_DEPENDENCIES = join(ROOT, "environment.yml")


def get_requirement_dependencies():
    """Extract dependencies from requirements.txt."""
    with open(REQ_DEPENDENCIES, "r", encoding="utf-8") as f:
        lines = f.readlines()
    return {req.strip() for req in lines if req.strip() and not req.strip().startswith("#")}


def get_meta_dependencies():
    """Extract the run dependencies from conda_recipe/meta.yaml."""
    with open(META_DEPENDENCIES, "r", encoding="utf-8") as f:
        meta_yaml = f.read()
    start = meta_yaml.index("build:")
    parsed = yaml.safe_load(meta_yaml[start:])
    run_deps = parsed["requirements"]["run"]
    return set(run_deps)


def get_env_dependencies():
    """Extract dependencies from environment.yml."""
    with open(ENV_DEPENDENCIES, "r", encoding="utf-8") as f:
        env_yaml = yaml.safe_load(f)
    return set(env_yaml["dependencies"])


def test_dependencies_are_aligned():
    """Ensure the dependencies in requirements.txt, meta.yaml, and environment.yml are aligned."""
    assert isfile(REQ_DEPENDENCIES), "requirements.txt does not exist"
    assert isfile(META_DEPENDENCIES), "meta.yaml does not exist"
    assert isfile(ENV_DEPENDENCIES), "environment.yml does not exist"

    req_deps = get_requirement_dependencies()
    meta_deps = get_meta_dependencies()
    env_deps = get_env_dependencies()

    for left, right, left_name, right_name in [
        (req_deps, meta_deps, "requirements.txt", "meta.yaml"),
        (req_deps, env_deps, "requirements.txt", "environment.yml"),
        (meta_deps, env_deps, "meta.yaml", "environment.yml"),
    ]:
        assert left.issubset(right), f"{left - right} is specified as a dependency in {left_name} but cannot be found in {right_name}"
