import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
import pytest

from hrl_v2.mechanistic_kit.codebook_followups import V18,V19,V20,TAIL_EPISODES
from hrl_v2.mechanistic_kit.windows_night_queue import WorkerJob,choose_work
from hrl_v2.platform_evidence import matching_engines


def test_priorities_and_budget():
    def arm(device):
        return {"key":device,"config":{"device":device,"scenario":"MMM"}}
    pending={V18:[arm("cuda"),arm("cpu")],V19:[arm("cpu")],V20:[arm("cpu")],"anchors":[arm("cpu")]}
    done={k:False for k in pending}
    assert choose_work(pending,{},done,False,4000)[1]["key"]=="cuda"
    assert choose_work(pending,{},done,False,100)[1]["key"]=="cpu"
    assert choose_work(pending,{"x":{"batch":V18}},done,True,4000)[0]==V20
    assert choose_work(pending,{},dict(done,**{V18:True,V20:True}),True,4000)[0]==V19
    assert TAIL_EPISODES==4000


def test_platform_matching_requires_observed_build_and_os():
    a={"host_os":"Linux","base_build":69232}
    assert matching_engines(a,a)
    assert not matching_engines(a,{"host_os":"Windows","base_build":97425})
    assert not matching_engines({"host_os":"unknown","base_build":None},{"host_os":"unknown","base_build":None})


@pytest.mark.skipif(os.name!="nt",reason="Windows Job Object lifetime")
def test_job_only_reaps_owned_child_tree(tmp_path):
    gate=tmp_path/"ready";pidfile=tmp_path/"child"
    code=("import sys,subprocess,time;from pathlib import Path\n"
          "while not Path(sys.argv[1]).exists():time.sleep(.03)\n"
          "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])\n"
          "Path(sys.argv[2]).write_text(str(p.pid));time.sleep(60)")
    job=WorkerJob()
    proc=subprocess.Popen([sys.executable,"-B","-c",code,str(gate),str(pidfile)],creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        job.attach(proc);gate.touch()
        limit=time.monotonic()+8
        while not pidfile.is_file() and time.monotonic()<limit:time.sleep(.05)
        child=psutil.Process(int(pidfile.read_text()))
        job.close()
        proc.wait(timeout=8);psutil.wait_procs([child],timeout=5)
        assert not child.is_running()
        assert psutil.Process(os.getpid()).is_running()
    finally:
        job.close()
        if proc.poll() is None:proc.terminate();proc.wait(timeout=5)
