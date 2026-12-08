import shutil
import subprocess
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from dexmani_policy.training import config
from dexmani_policy.training.logging import ExperimentLogger


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def test_local_and_remote_source_revision(tmp_path, monkeypatch):
    repo = tmp_path / "checkout"
    script = repo / "scripts/remote/train_remote.sh"
    script.parent.mkdir(parents=True)
    shutil.copy(Path(__file__).resolve().parents[1] / "scripts/remote/train_remote.sh", script)
    git(repo, "init", "-q")
    git(repo, "add", "scripts")
    git(repo, "-c", "user.name=Tester", "-c", "user.email=test@example.org",
        "commit", "-qm", "snapshot")
    commit = git(repo, "rev-parse", "HEAD")
    monkeypatch.delenv("DEXMANI_POLICY_GIT_COMMIT", raising=False)
    monkeypatch.delenv("DEXMANI_POLICY_GIT_DIRTY", raising=False)
    cfg = OmegaConf.create({})
    OmegaConf.set_struct(cfg, True)
    for dirty in (False, True):
        if dirty:
            (repo / "new_source.py").touch()
        config.record_code_revision(cfg, source_dir=repo)
        assert cfg.code_revision == {"git_commit": commit, "git_dirty": dirty}
        command = subprocess.check_output([
            "bash", str(script), "--dry-run", "--host", "example", "--repo", "/srv/repo",
            "--data-root", "/data", "--run", "/runs/new", "--python", "/bin/python",
            "--gpu", "0", "--", "dp3",
        ], cwd=tmp_path, text=True)
        assert f"DEXMANI_POLICY_GIT_COMMIT={commit} " in command
        assert f"DEXMANI_POLICY_GIT_DIRTY={str(dirty).lower()} " in command
    (repo / "new_source.py").unlink()
    script.write_text(script.read_text() + "\n")
    config.record_code_revision(cfg, source_dir=repo)
    assert cfg.code_revision.git_dirty is True
    config.record_code_revision(cfg, source_dir=tmp_path)
    assert cfg.code_revision == {"git_commit": None, "git_dirty": None}


@pytest.mark.parametrize("dirty", [True, False])
def test_snapshot_env_and_legacy_resume(tmp_path, monkeypatch, dirty):
    monkeypatch.setenv("DEXMANI_POLICY_GIT_COMMIT", "a" * 40)
    monkeypatch.setenv("DEXMANI_POLICY_GIT_DIRTY", str(dirty).lower())
    cfg = OmegaConf.create({"workspace": {"output_dir": str(tmp_path), "wandb_enabled": False}})
    ExperimentLogger(cfg).close()
    assert OmegaConf.load(tmp_path / "config.yaml").code_revision == {"git_commit": "a" * 40, "git_dirty": dirty}
    del cfg.code_revision
    ExperimentLogger(cfg, resume_step=0).close()
    assert "code_revision" not in OmegaConf.load(tmp_path / "config.yaml")
