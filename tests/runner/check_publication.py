# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise the real Git artifact publisher against an isolated disposable remote."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

publisher = Path(__file__).with_name("publish_artifacts.py").resolve()
snapshot = Path(__file__).with_name("snapshot.py").resolve()

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    env = {k:v for k,v in os.environ.items() if not k.startswith("GIT_CONFIG")}
    env.update(GIT_CONFIG_GLOBAL=str(root/"gitconfig"), GIT_CONFIG_NOSYSTEM="1",
               GIT_TERMINAL_PROMPT="0", GIT_ALLOW_PROTOCOL="file")
    def git(*args):
        return subprocess.check_output(["git", *map(str,args)], env=env, text=True).strip()
    remote = root/"remote.git"
    source = root/"source"
    git("init","--bare",remote)
    git("init",source)
    (source/".gitignore").write_text("*.log\n")
    git("-C",source,"add",".gitignore")
    git("-C",source,"-c","user.name=Test","-c","user.email=test@example.invalid",
        "commit","--allow-empty","-m","synthetic fixture")
    ref = "evidence/testing/synthetic"
    git("-C",source,"push",remote,"HEAD:refs/heads/"+ref)
    git("config","--global","url."+remote.as_uri()+".insteadOf","https://github.com/test/fixture.git")
    run = root/"run"
    task = run/"evidence/tasks/pilot-0"
    task.mkdir(parents=True)
    (task/"result.txt").write_text("0")
    attempt = run/"attempt"
    attempt.mkdir()
    (attempt/"source-sha.txt").write_text("a"*40)
    (attempt/"exit-code.txt").write_text("1")
    (attempt/"test.log").write_text("tests/unit/test_fixture.py::test_failure FAILED [100%]\nE AssertionError: private message\n")
    subprocess.run([sys.executable,str(snapshot),str(run),str(attempt)],check=True)
    prefix = "evidence/testing/synthetic"
    argv = [sys.executable,str(publisher),str(attempt),"test/fixture",ref,prefix]
    def publish(ok):
        proc = subprocess.run(argv,env=env,capture_output=True,text=True)
        if (proc.returncode == 0) != ok:
            raise RuntimeError(proc.stdout+proc.stderr)
        return proc
    def head():
        return git("--git-dir",remote,"rev-parse","refs/heads/"+ref)
    initial=head()
    # Simulate transport failure before successful retry.
    remote.rename(root/"offline.git")
    publish(False)
    (root/"offline.git").rename(remote)
    assert head()==initial
    publish(True)
    published=head()
    assert published!=initial
    assert git("--git-dir",remote,"show",published+":"+prefix+"/artifacts/pilot-0/result.txt")=="0"
    for name in ("report.md", "results.json", "execution.log", "manifest.json"):
        actual = git("--git-dir",remote,"show",published+":"+prefix+"/artifacts/"+name)
        assert actual == (attempt/"artifacts"/name).read_text().strip(), name
    assert "AssertionError" in (attempt/"artifacts/execution.log").read_text()
    assert "private message" not in (attempt/"artifacts/execution.log").read_text()
    publish(True)
    assert head()==published
    file=attempt/"artifacts/pilot-0/result.txt"
    file.write_text("1")
    assert "digest mismatch" in publish(False).stderr.lower()
    assert head()==published
    # A locally valid but different manifest cannot overwrite existing evidence.
    manifest=attempt/"artifacts/manifest.json"
    data=json.loads(manifest.read_text())
    data["pilot-0/result.txt"]={"bytes":file.stat().st_size,"sha256":hashlib.sha256(file.read_bytes()).hexdigest()}
    manifest.write_text(json.dumps(data))
    assert "conflicting published artifacts" in publish(False).stderr.lower()
    assert head()==published
    print("Publication smoke: transport retry, exact bytes, idempotence, corruption and conflict rejection passed.")
