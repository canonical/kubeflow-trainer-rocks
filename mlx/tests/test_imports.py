# Copyright 2026 Canonical Ltd.
# See LICENSE file for licensing details.
import subprocess
import pytest

@pytest.mark.parametrize(
    "package,version",
    [
        ("mlx", "0.32.4"),
        # Installed by the mlx[cuda13] extra.
        ("mlx-cuda-13", "0.32.4"),
        ("mlx-data", "0.1.0"),
        ("mlx-lm", "0.31.3"),
        ("datasets", "5.1.0"),
    ],
)
def test_package_version(rock_container, package, version):
    """Test installed package versions match the pins in upstream requirements.txt."""
    result = subprocess.run(
        [
            "docker",
            "exec",
            rock_container[1],
            "python",
            "-c",
            f"from importlib.metadata import version; print(version('{package}'))",
        ],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == version