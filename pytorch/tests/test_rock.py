# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.
import subprocess

import pytest


def test_container_is_running(rock_container):
    """Test that the container keeps running."""
    result = subprocess.run(
        ["docker", "inspect", "-f", "{{.State.Running}}", rock_container[1]],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "true"


@pytest.mark.parametrize("path", ["/opt/venv", "/opt/uv"])
def test_venv_ownership(rock_container, path):
    """Test that the venv and its managed interpreter are owned by the non-root user."""
    result = subprocess.run(
        ["docker", "exec", rock_container[1], "stat", "-c", "%u:%g", path],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "584792:584792"


@pytest.mark.parametrize("binary", ["/opt/venv/bin/python", "/opt/venv/bin/torchrun"])
def test_venv_artifacts(rock_container, binary):
    """Test that expected binaries are installed in the uv-managed venv."""
    subprocess.run(
        ["docker", "exec", rock_container[1], "test", "-x", binary], check=True
    )


def test_security_manifest(rock_container):
    """Test that the dpkg/os-release manifest required by the security team is present."""
    subprocess.run(
        [
            "docker",
            "exec",
            rock_container[1],
            "test",
            "-s",
            "/usr/share/rocks/dpkg.query",
        ],
        check=True,
    )


@pytest.mark.parametrize(
    "env_var,expected",
    [
        ("VIRTUAL_ENV", "/opt/venv"),
        ("NVIDIA_VISIBLE_DEVICES", "all"),
        ("NVIDIA_DRIVER_CAPABILITIES", "compute,utility"),
        ("PYTORCH_VERSION", "2.15.0"),
    ],
)
def test_environment_variables(rock_container, env_var, expected):
    """Test that the rock sets the expected environment variables to their expected values."""
    result = subprocess.run(
        ["docker", "exec", rock_container[1], "printenv", env_var],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == expected