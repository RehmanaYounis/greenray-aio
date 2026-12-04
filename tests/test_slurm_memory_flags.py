"""--mem, --mem-per-cpu and --mem-per-gpu are mutually exclusive: two of them end the command and submit nothing."""

from __future__ import annotations

import pytest

from greenray.core.shell import Shell
from greenray.core.state import make_cluster

EXCLUSIVE = "fatal: --mem, --mem-per-cpu, and --mem-per-gpu are mutually exclusive."
PAIRS = [
    "--mem=4G --mem-per-cpu=1G",
    "--mem-per-cpu=1G --mem=4G",
    "--mem=4G --mem-per-gpu=1G --gres=gpu:1",
    "--mem-per-cpu=1G --mem-per-gpu=1G --gres=gpu:1",
    "--mem=4G --mem-per-cpu=1G --mem-per-gpu=1G --gres=gpu:1",
    "--mem 4G --mem-per-cpu 1G",
]


def cluster() -> Shell:
    return Shell(make_cluster())


def jobs(shell: Shell) -> list[str]:
    return shell.run("sacct -X -n -P --format=JobID,ReqMem").split()


@pytest.mark.parametrize("flags", PAIRS)
def test_sbatch_refuses_two_memory_options_and_creates_no_job(flags):
    s = cluster()
    assert s.run(f"sbatch {flags} --wrap=hostname").strip() == f"sbatch: {EXCLUSIVE}"
    assert jobs(s) == [] and s.run("squeue -h") == ""
    assert s.run("sbatch --wrap=hostname").strip() == "Submitted batch job 1001"  # and no job id was used up


@pytest.mark.parametrize(("command", "prog"), [("srun {} hostname", "srun"), ("salloc {} hostname", "salloc")])
def test_srun_and_salloc_refuse_them_too(command, prog):
    s = cluster()
    assert s.run(command.format(PAIRS[0])).strip() == f"{prog}: {EXCLUSIVE}"
    assert jobs(s) == []


@pytest.mark.parametrize(
    ("flags", "req_mem", "shown"),
    [
        ("--mem=4G", "4G", "MinMemoryNode=4G"),
        ("--mem-per-cpu=2G -c 4", "8G", "MinMemoryCPU=2G"),
        ("--mem-per-gpu=8G --gres=gpu:2", "16G", "MinMemoryGPU=8G"),
    ],
)
def test_one_memory_option_alone_is_accepted(flags, req_mem, shown):
    s = cluster()
    assert s.run(f"sbatch {flags} --wrap='sleep 600'").strip() == "Submitted batch job 1001"
    assert jobs(s) == [f"1001|{req_mem}"]
    assert shown in s.run("scontrol show job 1001")
    assert "dgx-" in s.run(f"srun {flags} hostname")


def test_a_script_that_names_two_memory_options_is_refused():
    s = cluster()
    s.run("printf '#!/bin/bash\\n#SBATCH --mem=4G\\n#SBATCH --mem-per-cpu=1G\\nhostname\\n' > /root/both.sbatch")
    assert s.run("sbatch /root/both.sbatch").strip() == f"sbatch: {EXCLUSIVE}"
    assert jobs(s) == []
    s.run("printf '#!/bin/bash\\n#SBATCH --mem=4G\\nhostname\\n' > /root/one.sbatch")
    assert s.run("sbatch /root/one.sbatch").strip() == "Submitted batch job 1001"
    assert jobs(s) == ["1001|4G"]


def test_test_only_reports_the_conflict_as_well():
    s = cluster()
    assert EXCLUSIVE in s.run(f"sbatch --test-only {PAIRS[0]} --wrap=hostname")
    assert jobs(s) == []
