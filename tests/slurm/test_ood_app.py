"""The OOD jobs app: every route answers on fake data, and the POST defences refuse what they must."""

from __future__ import annotations

import dataclasses
import html
import io
import json
import os
import re
import signal
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs
from wsgiref.util import setup_testing_defaults

import gpu_jobs
import jobs_view
import pytest
import site_config
import specs
from conftest import SLURM, a_record

sys.path.insert(0, str(SLURM / "ood_app"))
import app

HOST = "ood.example:8080"
MOUNT = "/pun/sys/gpujobs"  # where OOD serves the app (Passenger's SCRIPT_NAME)


def queued(job_id: str, user: str, name: str = "proj:normal:train", partition: str = "normal") -> gpu_jobs.QueuedJob:
    # 60 GiB: slurm's request, after an `scontrol update` the record's "4G" never saw
    return gpu_jobs.QueuedJob(job_id, partition, "RUNNING", "None", name, user=user, gpus=1, mem_mb=61440,
                              node="gpu-node-1")


class Fake:
    """Backend fakes plus a record of what ran."""

    def __init__(self, viewer: str = "alice", admin: bool = False, name: str = "proj:normal:train") -> None:
        self.ran: list[list[str]] = []
        self.headers: dict[str, str] = {}  # of the last response
        self.asked: list[tuple[str, str | None]] = []  # (job id, the slurm user the record must belong to)
        record = {"what": "a run", "job_class": "normal", "mem": "4G", "project": "proj", "command": ["python", "x.py"], "log": "/logs/x.log"}
        self.backend = app.Backend(
            queue=lambda: [queued("7", "alice", name), queued("8", "bob", partition="steady")],
            record=lambda job_id, user=None: self.asked.append((job_id, user)) or record,
            events=lambda _j: [gpu_jobs.Event("7", "pause", "alice", 1_700_000_000_000_000_000),
                               gpu_jobs.Event("7", "push_back", "root", 1_700_000_100_000_000_000,
                                              {"node": "laptop", "free_mb": 7300}),
                               gpu_jobs.Event("7", "idle", "slurm", 1_700_000_200_000_000_000, {"message": "holds 8 cores"}),
                               gpu_jobs.Event("7", "idle", "alice", 1_700_000_300_000_000_000, {"message": "forged by alice"}),
                               gpu_jobs.Event("7", "memory_stop", "slurm", 1_700_000_400_000_000_000, {"message": "held 9 GB"}),
                               gpu_jobs.Event("7", "memory_stop", "alice", 1_700_000_500_000_000_000, {"message": "forged stop"})],
            elapsed=lambda: {"7": "1:00"},
            efficiency=lambda job_id, record=None: jobs_view.Efficiency(job_id, 4 * 1024**3, None, None, 0.5),
            history=lambda *_a: [],
            log_tail=lambda path, text=None, errors_only=False: f"tail of {path} {text} {errors_only}",
            viewer=lambda: viewer,
            is_admin=lambda user: admin and user == viewer,
            metrics_on=lambda: True,
            run=lambda argv: (self.ran.append(argv) or 0, "done"),
            python="py",
            slurm_dir=Path("/slurm"),
            host=lambda: "box",
            keeper=lambda: {"blockers": []},
            idle=lambda: [{"waiting": "596", "rule": "memory", "idle": "the GPU unreserved", "holders": [
                {"job": "611", "project": "p<b>", "amount": "24.0 GB", "job_class": "restart", "movable": False}]}],
            elsewhere=dict,  # never the machine's own
            other_sites=list,
            pool=app.pool_view.Pool,
            pool_site=lambda: None,  # never the viewer's own machines, nor their accounting and account books
            live_memory=lambda _j: {"gpu": 3 * 1024**3},
            finished=lambda _j: None,
            now=lambda: datetime(2026, 10, 19, 12, 0),  # noqa: DTZ001 - local, like the times sacct prints
            project_slots=lambda: {"proj": 0},
            capacity=lambda: {"cpus": 20, "cpus_used": 8, "mem_mb": 102400, "mem_used_mb": 65536, "gpus": 1, "gpus_used": 1,
                              "nodes": 1, "here": 1},
            node_capacity=lambda: [],  # one machine: never the live cluster's
            partition_tiers=lambda: None,  # never the live cluster's
            machine=lambda: {"mem_total": 120 * 1024**3, "mem_used": 110 * 1024**3, "cores": 20, "cores_busy": 3.0},
            card=lambda: gpu_jobs.CardReading(1, 0, 72.4),
        )
        self.application = app.make_application(self.backend)


def call(fake: Fake, path: str, method: str = "GET", body: object | None = None, headers: dict[str, str] | None = None):
    environ: dict[str, object] = {}
    setup_testing_defaults(environ)
    route, _, query = path.partition("?")
    payload = json.dumps(body).encode() if body is not None else b""
    environ.update(PATH_INFO=route, QUERY_STRING=query, REQUEST_METHOD=method, HTTP_HOST=HOST, SCRIPT_NAME=MOUNT)
    environ.update({"wsgi.input": io.BytesIO(payload), "CONTENT_LENGTH": str(len(payload))})
    if method == "POST":
        environ.update(CONTENT_TYPE="application/json", HTTP_ORIGIN=f"http://{HOST}")
    for key, value in (headers or {}).items():
        if value:
            environ[key] = value
        else:
            environ.pop(key, None)
    seen: list[str] = []

    def start_response(status: str, response_headers: list[tuple[str, str]]) -> None:
        seen.append(status)
        fake.headers = dict(response_headers)

    out = b"".join(fake.application(environ, start_response))
    return seen[0], out.decode()


@pytest.mark.parametrize(
    "path",
    [
        "/", "/api/jobs", "/job/7", "/job/8", "/history", "/projects?bucket=week", "/machines", "/static/app.js", "/static/app.css",
        "/api/job/7/log?text=oom&errors=1", "/api/job/7/pause-preview",
    ],
)
def test_every_get_route_answers(path: str) -> None:
    fake = Fake()
    status, body = call(fake, path)
    assert status == "200 OK", body
    assert fake.headers["Cache-Control"] == "no-store" and fake.headers["X-Content-Type-Options"] == "nosniff"
    assert "default-src 'self'" in fake.headers["Content-Security-Policy"]
    # a queued job's record is asked for as the user slurm says owns the job, so a record another user wrote is ignored
    assert all(user == {"7": "alice", "8": "bob"}[job_id] for job_id, user in fake.asked)
    if path == "/":
        assert numbers(body) == {"All machines": [2, 0], "gpu-node-1": [2, 0]} and "wait for" not in body.split('id="h-queue"')[0].replace("Idle while jobs wait", "")
        assert "Job #596 waits for memory with the GPU unreserved; held by #611 p&lt;b&gt; holds 24.0 GB (restart, cannot be moved)" in body  # the agent's idle finding, escaped
        waiting = gpu_jobs.QueuedJob("9", "normal", "PENDING", "Dependency", "p:restart:x", dependency="afterok:2203:2206")
        upstream = gpu_jobs.QueuedJob("2203", "normal", "PENDING", "Resources", "p:restart:store<b>")
        waits = app._waits_on(waiting, {"2203": upstream}, {"2203": {"what": "put the <scores> in"}})
        # one job waited for is named and linked; more fold behind one line, kept open across the 10 s refresh by its key
        assert app._waits_cell(waits[:1], "/r/") == 'after&nbsp;<a href="/r/job/2203">store&lt;b&gt;</a>'
        assert app._waits_cell(waits, "/r/", "9") == (
            '<details class="waits" data-key="waits-9"><summary>after 2 jobs</summary><ul class="waits">'
            '<li><a href="/r/job/2203">store&lt;b&gt;</a> <span class="jobid">#2203</span></li>'
            '<li><a href="/r/job/2206">job 2206</a> <span class="jobid">#2206</span></li></ul></details>')
        assert "GiB" not in body and "MiB" not in body and "64.4 GB" in body  # slurm's request now (60 x 2^30 bytes), not the record's 4G
        assert '<td class="where"><span class="place">gpu-node-1</span></td>' in body  # where a running job is; a pushed-back job's timeline says why it moved
        job_page = call(fake, "/job/7")[1]
        assert "<dt>Checked before queuing</dt><dd>—</dd>" in job_page  # a record from before D47
        assert [app._checked(c) for c in ({"none": "one-off"}, {"command": "make check", "exit": 0, "seconds": 3.2},
                                          {"command": "make check", "reused_from": 1.0}, {"policy": "off"})] == [
            "no check: one-off", "`make check` passed in 3.2 s", "`make check` passed earlier (reused)", "not stated (policy off)"]
        assert "Pushed back: 7.3 GB free on laptop" in job_page
        assert "Idle finding: holds 8 cores" in job_page and "forged by alice" not in job_page  # only the agent's (D41)
        assert "Stopped for memory: held 9 GB" in job_page and "forged stop" not in job_page  # (D44)
        assert ">Normal</span></td>" in body  # each row tells its priority
        noon = datetime(2026, 10, 19, 12, 0)  # noqa: DTZ001 - local, like the fake's now
        # a finished job: how long it waited to start; one cancelled before it started, until it ended
        at = lambda h, m: datetime(2026, 10, 19, h, m)  # noqa: DTZ001, E731 - local, like the times sacct prints
        row = jobs_view.HistoryRow("5", "p:normal:x", "p", "ann", "normal", "COMPLETED", "0:0", at(9, 0), at(10, 30), at(11, 0), 1800, 1, None)
        history = lambda one: app.history_page(app.replace(fake.backend, history=lambda *_a: [one], now=lambda: noon), {})  # noqa: E731
        assert "09:00<div class=\"why\">waited 1 h 30 min</div>" in history(row)
        assert re.search(r'data-k="started"[^>]*>10:30</td><td[^>]*data-k="ended"[^>]*>11:00</td>', history(row))  # when it finished, beside Started
        never = dataclasses.replace(row, state="CANCELLED", start=None, elapsed_s=0)
        assert "waited 2 h 00 min" in history(never)
        # D48: a finished job's memory is accounting's (an `scontrol update` never reaches the record's 4G), and a job
        # waiting for room is told, per node, what it lacks and who holds it
        gone = jobs_view.HistoryRow("12", "proj:normal:train", "proj", "alice", "normal", "COMPLETED", "0:0", at(9, 0),
                                    at(9, 5), at(10, 0), 3300, 1, 30 * 1024**3)
        backend = fake.backend
        fake.application = app.make_application(dataclasses.replace(backend, finished=lambda _j: gone))
        assert f"<dt>Memory asked</dt><dd>{app.esc(app._size(30 * 1024**3))}</dd>" in call(fake, "/job/12")[1]
        waiting_job = dataclasses.replace(queued("13", "alice"), state="PENDING", reason="Resources", node="", mem_mb=20000)
        row = {"name": "gpu-node-1", "state": "MIXED", "partitions": "normal", "cpus": 20, "cpus_used": 4, "mem_mb": 70000,
               "mem_used_mb": 61440, "gpus": 1, "gpus_used": 1, "shards": 0, "shards_used": 0}
        fake.application = app.make_application(dataclasses.replace(
            backend, queue=lambda: [queued("7", "alice"), waiting_job], node_capacity=lambda: [row],
            site=lambda: SimpleNamespace(nodes=[], remotes={}, outside={}, cpu_job_cap=None, service=None,
                                         pause_lower_levels=False, portal=SimpleNamespace(mode=site_config.PortalMode.OFF))))
        assert "it lacks 12.0 GB memory and 1 GPU, held by #7 proj 64.4 GB" in call(fake, "/job/13")[1]
        fake.application = app.make_application(backend)


def test_accepted_posts_run_exactly_the_expected_argv() -> None:
    fake = Fake()
    assert json.loads(call(fake, "/api/job/7/pause", "POST", {"lose_progress": True, "evil": "; rm"})[1]) == {"ok": True, "output": "done"}
    call(fake, "/api/job/7/pause", "POST", {"lose_progress": "yes", "until_done": ["x"], "until_minutes": True, "open_ended": 1})
    call(fake, "/api/job/7/pause", "POST", {"until_done": " --open-ended ", "until_minutes": 90, "reason": "a b"})
    call(fake, "/api/job/7/pause", "POST", {"open_ended": True, "reason": "owner decides"})
    call(fake, "/api/job/7/resume", "POST", {})
    call(fake, "/api/job/7/kill", "POST", {})
    call(fake, "/api/job/7/pause-preview")
    assert fake.ran == [
        ["py", "/slurm/pause.py", "7", "--lose-progress"],
        ["py", "/slurm/pause.py", "7"],
        ["py", "/slurm/pause.py", "7", "--until-time=+90m", "--until-done=--open-ended", "--reason=a b"],
        ["py", "/slurm/pause.py", "7", "--open-ended", "--reason=owner decides"],
        ["py", "/slurm/resume.py", "7"],
        ["py", "/slurm/kill.py", "7"],
        ["py", "/slurm/pause.py", "7", "--dry-run"],
    ]


def test_part_time_card_is_the_admins_and_its_buttons_leave_requests_the_agent_reads(tmp_path: Path) -> None:
    site = site_config.parse({"name": "t", "nodes": [
        {"name": "head", "cpus": 8, "real_memory_mb": 60000},
        {"name": "lap", "cpus": 8, "real_memory_mb": 30000, "part_time": True, "address": "10.0.0.2", "keep_cpus": "0-3"}]})
    state = app.PartTimeState(closed=True, reason="gpujobs-check: 4 GB free", free_mb=3500, resume_jobs=2, extra={"close_below_mb": 7000},
                              copied_at=0)
    plain, boss = Fake(), Fake(viewer="root", admin=True)
    for fake in (plain, boss):
        fake.backend.site, fake.backend.requests_dir = (lambda: site), tmp_path
        fake.backend.part_time_state = lambda names: {"lap": state}
    assert (app._available_mb("available_mb=10284"), app._available_mb("a note"), app._available_mb("")) == (10284, None, None)
    assert 'data-part-time="switch"' not in call(plain, "/")[1]
    page = call(boss, "/")[1]  # a machine that takes none of the admin's own jobs keeps its switch
    lap = app.pool_view.Machine("lap", app.pool_view.Terms("Laptop", "root"), app.pool_view.State.CLOSED, "Closed", lent=True, cores=4)
    listed = app.make_application(app.replace(boss.backend, pool=lambda: app.pool_view.Pool((lap,))))
    boss.application, default = listed, boss.application
    rowed = call(boss, "/")[1]
    boss.application = default
    assert rowed.count('data-part-time="switch"') == 2 and "Not for your jobs" not in rowed
    rowed = rowed[rowed.index('id="h-pool"'):]
    assert rowed.index(">Laptop</a>") < rowed.index('data-part-time="switch"') < rowed.index('id="h-queue"')  # in the machine's row, and in what a phone opens of it
    assert '<input type="checkbox" data-part-time="switch" data-node="lap"> Accept jobs' in page and "Part-time machines" not in page
    assert "3.5 GB" in page and 'data-jobs="2"' in page and 'name="close_below_gb" type="number" step="any" min="0" value="7"' in page
    assert "Job state last copied from this machine:" in page and "read from the shared state directory" not in page
    shared = dataclasses.replace(site, shared_state=True)
    boss.backend.site = lambda: shared
    assert "read from the shared state directory" in call(boss, "/")[1] and "last copied" not in call(boss, "/")[1]
    boss.backend.site = lambda: site
    assert call(plain, "/api/part-time/lap/close", "POST", {})[0][:3] == "403" and list(tmp_path.iterdir()) == []
    assert call(boss, "/api/part-time/head/close", "POST", {})[0][:3] == "404"  # a full node is not lent
    assert json.loads(call(boss, "/api/part-time/lap/thresholds", "POST", {"close_below_gb": 9, "evil": "x"})[1])["ok"]
    (request,) = tmp_path.glob("part_time-lap-*.json")
    assert json.loads(request.read_text()) == {"action": "thresholds", "close_below_gb": 9}
    request.unlink()
    for bad in (float("nan"), float("inf"), -float("inf")):  # sent as JSON's NaN/Infinity, which Python parses
        assert call(boss, "/api/part-time/lap/resources", "POST", {"jobs_memory_gb": bad})[0][:3] == "400"
    assert list(tmp_path.glob("part_time-*.json")) == []



def test_the_maintenance_banner_is_the_admins_and_its_buttons_leave_requests_for_the_restart_slot(tmp_path: Path) -> None:
    site = site_config.parse({"name": "t", "nodes": [{"name": "head", "cpus": 8, "real_memory_mb": 60000}],
                              "maintenance": {"status_file": "/slot/status.json", "request_dir": str(tmp_path)}})
    plain, boss = Fake(), Fake(viewer="root", admin=True)
    now = int(boss.backend.now().timestamp())
    status: dict[str, object] = {"updated": now, "state": "planned", "planned_at": now + 3600, "detail": "waits for jobs",
                                 "waiting": [{"kind": "kernel", "summary": "new kernel <b>6.17</b>"}]}
    for fake in (plain, boss):
        fake.backend.site = lambda: site
        fake.backend.maintenance_status = lambda _path: status
    assert "Updates waiting for a restart" not in call(plain, "/")[1]  # admins only (D3)
    page = call(boss, "/")[1]
    assert "new kernel &lt;b&gt;6.17&lt;/b&gt;" in page  # escaped: another program wrote it
    assert page.count("waits for jobs") == 1 and "A restart is planned" not in page  # the plan's own sentence, said once
    boss.backend.maintenance_status = lambda _path: {**status, "detail": ""}
    assert "A restart is planned for" in call(boss, "/")[1]
    boss.backend.maintenance_status = lambda _path: {**status, "state": "failed"}
    assert "The last restart window failed." in call(boss, "/")[1] and "waits for jobs" in call(boss, "/")[1]
    assert 'data-maintenance="restart_now"' in page and 'data-maintenance="skip_week"' in page
    for unavailable in (None, {**status, "updated": now - app.MAINTENANCE_STALE_S - 1}, {**status, "updated": now + 3600},
                        {**status, "state": "rebooting"}, {**status, "waiting": "kernel"}):
        boss.backend.maintenance_status = lambda _path, raw=unavailable: raw
        assert "Maintenance status unavailable" in call(boss, "/")[1]  # never read as "nothing waits"
    boss.backend.maintenance_status = lambda _path: {**status, "state": "none", "waiting": []}
    assert "Updates waiting for a restart" not in call(boss, "/")[1]  # nothing waits: no banner
    boss.backend.maintenance_status = lambda _path: status
    boss.backend.can_write = lambda _path: False  # an admin the slot's folder does not admit gets no buttons
    assert "data-maintenance" not in call(boss, "/")[1] and "not writable for you" in call(boss, "/")[1]
    assert call(plain, "/api/maintenance/restart_now", "POST", {})[0][:3] == "403" and list(tmp_path.iterdir()) == []
    assert call(boss, "/api/maintenance/reboot", "POST", {})[0][:3] == "404"
    assert json.loads(call(boss, "/api/maintenance/skip_week", "POST", {})[1])["ok"]
    (request,) = tmp_path.glob("root-*-skip_week.json")
    assert json.loads(request.read_text())["action"] == "skip_week"
    boss.backend.site = lambda: dataclasses.replace(site, maintenance=None)
    assert "Updates waiting" not in call(boss, "/")[1] and call(boss, "/api/maintenance/skip_week", "POST", {})[0][:3] == "404"


def test_the_log_of_a_job_that_ran_on_a_part_time_machine_is_its_copied_back_one(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = Fake()
    fake.backend.log_tail = lambda path, text=None, errors_only=False: "" if path == "/copy/x.log" else jobs_view.NO_LOG
    monkeypatch.setattr(gpu_jobs, "remote_log", lambda job, log, user=None: Path("/copy/x.log") if job == "7" else None)
    assert json.loads(call(fake, "/api/job/7/log")[1]) == {"log": ""}
    assert json.loads(call(fake, "/api/job/8/log")[1]) == {"log": jobs_view.NO_LOG}


def test_a_fifo_script_and_a_bad_content_length_never_hang_or_run(tmp_path: Path) -> None:
    fifo = tmp_path / "job.sbatch"
    os.mkfifo(fifo)
    fake = Fake()
    fake.backend.record = lambda _j, user=None: {"script": str(fifo), "command": ["x"]}
    signal.signal(signal.SIGALRM, lambda *_: pytest.fail("the job page blocked on the script"))
    signal.alarm(5)
    try:
        status, page = call(fake, "/job/7")
    finally:
        signal.alarm(0)
    assert status == "200 OK" and app.NOT_SHOWN in page
    for length, refused in (("-1", "400"), ("x", "400"), (str(app.MAX_BODY + 1), "413")):
        status, _ = call(fake, "/api/job/7/pause", "POST", {}, {"CONTENT_LENGTH": length})
        assert status.startswith(refused)
    assert fake.ran == []
    assert call(Fake(), "/api/job/7/log?errors=0")[1].endswith("None False\"}")  # only errors=1 turns the filter on: nothing in this log looks like an error
    assert call(Fake(), "/api/job/7/log?errors=1")[1] == '{"log": ""}'


def test_values_are_html_escaped() -> None:
    fake = Fake(name="<script>alert(1)</script>:normal:x")
    for path in ("/", "/job/7"):
        _, page = call(fake, path)
        assert "<script>alert" not in page
        assert "&lt;script&gt;alert(1)" in page


@pytest.mark.parametrize(
    ("viewer", "admin", "shown"), [("alice", False, True), ("carol", False, False), ("carol", True, True)]
)
def test_buttons_follow_can_act(viewer: str, admin: bool, shown: bool) -> None:
    _, page = call(Fake(viewer, admin), "/job/7")
    assert ('data-action="kill"' in page) is shown
    assert (app.esc(app.CANNOT_ACT) in page) is not shown  # someone who cannot act is told why there are no buttons
    held = gpu_jobs.QueuedJob("9", "steady", "PENDING", "JobHeldUser", "n")
    assert 'data-action="pause"' not in app._buttons_html(held, steady=False)  # paused already
    assert 'data-action="resume"' in app._buttons_html(held, steady=False)
    # one slurm suspended for a service job (D20) resumes by itself: no Resume button, and the page says so
    suspended = gpu_jobs.QueuedJob("10", "cpu", "SUSPENDED", "None", "n")
    assert 'data-action="resume"' not in app._buttons_html(suspended, steady=False)
    assert app._queue_state(suspended)[1] == "Paused (goes on by itself)"
    assert 'data-action="resume"' not in page  # job 7 runs: nothing to resume
    assert "/pun/sys/jobstats/7" in page
    # links are absolute from the mount: opened without its trailing slash, the page still finds its stylesheet
    # and asks for it by the installed files' version, so a browser holding an older copy fetches the new one
    assert f'href="{MOUNT}/static/app.css?v={app._assets_version()}"' in page


def test_a_running_jobs_cpu_seconds_are_read_from_the_agents_metrics_file(tmp_path: Path) -> None:
    (tmp_path / "metrics").mkdir()
    (tmp_path / "metrics" / "job_7.prom").write_text('gpujobs_job_cpu_seconds_total{jobid="7"} 90.500\n', encoding="utf-8")
    old = gpu_jobs.STATE_DIR
    gpu_jobs.STATE_DIR = tmp_path
    try:
        assert app._live_memory("7") == {"cpu_ms": 90500}
    finally:
        gpu_jobs.STATE_DIR = old


def test_both_tables_sort_search_and_filter_from_the_address(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app, "_today", lambda: date(2026, 10, 20))  # else 1 October is, on one day a year, the page's own "last 90 days"
    fake = Fake()
    fake.backend.queue = lambda: [app.replace(queued("7", "alice"), cpus=2), app.replace(queued("8", "bob", partition="steady"), cpus=8)]
    fake.application = app.make_application(fake.backend)

    def queue_of(path: str) -> str:  # the queue card's table only: other cards name the jobs too
        return call(fake, path)[1].split('data-live="queue">', 1)[1].split("</section>", 1)[0]

    assert queue_of("/").index('jobid">#7') < queue_of("/").index('jobid">#8')  # slurm's order by default
    flipped = queue_of("/?sort=cores&order=desc")
    assert flipped.index('jobid">#8') < flipped.index('jobid">#7') and 'aria-sort="descending"' in flipped  # most cores first
    only_bob = queue_of("/?user=bob&sort=cores&order=desc")
    assert 'jobid">#8' in only_bob and 'jobid">#7' not in only_bob
    assert "user=bob&amp;sort=cores&amp;order=asc#h-queue" in only_bob  # the heading flips the order, keeps the filter, leads back
    assert 'jobid">#7' in queue_of("/?q=ALICE+train") and 'jobid">#8' not in queue_of("/?q=ALICE+train")  # every word, any case
    assert "No jobs match" in queue_of("/?q=nobody") and "1 of 2 jobs" in call(fake, "/?user=bob")[1]
    assert 'value="bob" selected' in call(fake, "/?user=bob")[1]  # the form shows the view it made

    at = lambda h: datetime(2026, 10, 19, h)  # noqa: DTZ001, E731
    rows = [jobs_view.HistoryRow("5", "p:normal:short", "p", "ann", "normal", "COMPLETED", "0:0", at(8), at(9), at(10), 60, 1, None, node="n"),
            jobs_view.HistoryRow("6", "q:normal:long", "q", "bo", "normal", "FAILED", "1:0", at(8), at(9), at(11), 7200, 1, None, node="n"),
            jobs_view.HistoryRow("4", "q:normal:never", "q", "bo", "normal", "CANCELLED", "0:0", at(7), None, at(9), 0, 1, None)]
    fake.backend = dataclasses.replace(fake.backend, history=lambda *_a: rows)
    fake.application = app.make_application(fake.backend)
    history = lambda path: call(fake, path)[1]  # noqa: E731
    took = history("/history?since=2026-10-01&sort=took&order=desc")
    assert took.index('jobid">#6') < took.index('jobid">#5') < took.index('jobid">#4')  # never started: last either way
    assert 'jobid">#4' in history("/history?since=2026-10-01&q=never") and 'jobid">#5' not in history("/history?since=2026-10-01&q=never")
    assert "No job of these days matches" in history("/history?since=2026-10-01&q=nobody") and "Look in 90 days" in history("/history?q=nobody") and 'jobid">#4' in history("/history?since=2026-10-01&q=%234") and 'class="pager"' not in history("/history?since=2026-10-01&q=nobody")
    assert "q=never" in history("/history?since=2026-10-01&q=never&sort=job").split('class="pager"')[0]  # headings keep the search
    assert "#h-queue" not in history("/history?since=2026-10-01&q=never&sort=job").split('<a class="skip"')[1].split("</a>", 1)[1]


def test_a_colour_follows_its_project_and_the_rest_share_one_grey() -> None:
    day = lambda d: datetime(2026, 1, d)  # noqa: DTZ001, E731
    jobs = [(day(1), "old", 100.0), (day(1), jobs_view.OTHER_PROJECT, 999.0), *((day(1), f"p{i}", float(i)) for i in range(1, 9))]
    first = app.project_slots(jobs, day(2))
    assert sorted(first.values()) == list(range(8)) and set(first) == {"old", *(f"p{i}" for i in range(2, 9))}  # most used
    later = app.project_slots([*jobs, (day(20), "new", 50.0)], day(22))
    assert {p: later[p] for p in first if p != "p2"} == {p: s for p, s in first.items() if p != "p2"}  # nobody repainted
    assert later["new"] == first["p2"] and "p2" not in later  # the newcomer takes the colour the one it pushed out held
    app._SLOTS.set({"old": 0})
    rows = [app.usage.Period(day(1), p, 1.0) for p in ("old", "p1", "p2")]
    chart = app._chart(rows, [day(1)], ["old", "p1", "p2"], app.usage.Bucket.DAY)
    assert chart.count("other projects|") == 2 and "2.00 GPU-hours" in chart and "p1" not in chart  # one grey block, in the wide drawing and in the narrow one
    thin = app._chart([app.usage.Period(day(1), "old", 100.0), app.usage.Period(day(1), "p1", 0.1)], [day(1)], ["old", "p1"], app.usage.Bucket.DAY)
    assert thin.count("<rect") == 2 and "other projects</span>" not in thin and "old</span>" in thin  # a sliver whose colour nobody could tell is not drawn, nor named


def test_a_site_that_pauses_lower_levels_says_so_to_everyone_and_marks_the_jobs_that_give_way() -> None:
    """D59: a full machine must not read as taken; the note names no user."""
    site = site_config.parse({"name": "t", "nodes": [{"name": "gpu-node-1", "cpus": 8, "real_memory_mb": 60000}],
                              "pause_lower_levels": True, "priority_users": {"guest": "normal"}})
    fake = Fake()
    fake.backend.queue = lambda: [gpu_jobs.QueuedJob("9", "cpu_fill", "RUNNING", "None", "proj:resume:fill", user="bob",
                                                     level=gpu_jobs.Level.LOW, cpus=2, mem_mb=1024, node="gpu-node-1")]
    fake.backend.site = lambda: dataclasses.replace(site, pause_lower_levels=False)
    assert "Higher priority goes first" not in call(fake, "/")[1] and "pauses for" not in call(fake, "/job/9")[1]
    fake.backend.site = lambda: site
    page = call(fake, "/")[1]
    assert "count as at least normal" in page and "guest" not in page
    assert page.index('id="h-queue"') < page.index('id="h-recent"') < page.index("Higher priority goes first")  # jobs come first
    assert "pauses for" not in page  # not in the job's row: its own page says it
    assert "<dt>Gives way</dt><dd>pauses for higher-level or priority jobs</dd>" in call(fake, "/job/9")[1]


@pytest.mark.parametrize(("portal", "offered"), [
    ({"auth": "dex-local"}, True), ({"auth": "ssh"}, False), ({"auth": "proxy"}, False), ({"mode": "off"}, False),
])
def test_every_page_offers_sign_out_only_where_people_sign_in(portal: dict[str, str], offered: bool) -> None:
    """Without it, a person signed in by password had no way to the GitHub button (owner, 2026-12-22)."""
    site = site_config.parse({"name": "t", "nodes": [{"name": "gpu-node-1", "cpus": 8, "real_memory_mb": 60000}],
                              "portal": {"mode": "install", "server_name": "jobs.example", **portal}})
    fake = Fake()
    fake.backend.site = lambda: site
    assert ['<a href="/logout">Sign out</a>' in call(fake, path)[1] for path in ("/", "/history", "/job/7")] == [offered] * 3


def test_a_password_sign_in_is_offered_github_until_that_person_has_used_it(tmp_path, monkeypatch):
    """D63: one line, only for someone whose GitHub account is registered, gone for good after one GitHub sign-in."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    offer = "Next time you can sign in with GitHub instead, as <strong>al-ice</strong>"
    password = {"HTTP_X_GPUJOBS_GITHUB_OFFER": "al-ice"}
    assert offer + '. <a href="/logout">' in call(Fake(), "/", headers=password)[1]
    assert "github-offer" not in call(Fake(), "/")[1]  # no registered GitHub account: nothing to offer
    assert offer in call(Fake(), "/", headers=password)[1]  # seeing it does not end it
    assert "github-offer" not in call(Fake(), "/job/7", headers={"HTTP_X_GPUJOBS_SIGN_IN": "github"})[1]
    assert "github-offer" not in call(Fake(), "/", headers=password)[1]  # a password session elsewhere, afterwards
    monkeypatch.setenv("XDG_STATE_HOME", "/proc/nowhere")  # a home that cannot be written breaks nothing
    assert call(Fake(), "/", headers={"HTTP_X_GPUJOBS_SIGN_IN": "github"})[0] == "200 OK"


def test_a_machine_left_open_elsewhere_is_shown_until_it_is_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app, "_pool_site", lambda: None)
    assert app.Backend().elsewhere() == {}  # the page's own reader, which every other test here stands in for
    fake = Fake()
    assert "Open on your account" not in app.index_page(fake.backend)
    seen = app.guard.Elsewhere(at=datetime(2026, 10, 19, 11, 58).timestamp(), since={"": datetime(2026, 10, 18, 9, 5).timestamp(), "a<b>": 1.8e9})  # noqa: DTZ001
    closed = app.guard.Elsewhere(at=seen.at, since={})
    page = app.index_page(app.replace(fake.backend, elsewhere=lambda: {"colab": seen, "other": closed}))
    assert "Open on your account, outside this pool" in page and "one without a name (opened in a browser?)" in page
    assert "seen since 18 Oct 09:05, last looked at 19 Oct 11:58" in page and "a&lt;b&gt;" in page and "other:" not in page


def test_our_jobs_at_other_machines_are_rows_among_the_others() -> None:
    fake = Fake()
    at = datetime(2026, 10, 19, 9, 0).timestamp()  # noqa: DTZ001
    job = app.sites_view.Job
    helper = "gpujobs:resume:gj-7-1.host"  # as that slurm lists what a job here sends to the machine it drives
    sites = [app.OtherSite("far", (
                 job("1", "p:resume:over", "FAILED", submitted=at, started=at + 60, ended=at + 120), job("2", "p:resume:lost", app.sites_view.GONE, submitted=at + 5),
                 job("3", "p:resume:next<script>", "PENDING", "Resources", gpus=1, what="a \"study\" of /mnt/x", submitted=at),
                 job("5", helper, "RUNNING", node="n1", gpus=1, submitted=at, started=at))),
             app.OtherSite("near", (job("4", "q:resume:busy", "RUNNING", node="n1", gpus=2, submitted=at, started=at + 30),))]
    far = site_config.Remote("box", "sync", access=site_config.Access(title="The <far> server"))
    backend = app.replace(fake.backend, other_sites=lambda: sites, pool_site=lambda: app.replace(site_config.load(), remotes={"far": far}))
    page = app.index_page(backend, "/r/")
    jobs, recent = page[page.index('id="h-queue"'):page.index('id="h-recent"')], page[page.index('id="h-recent"'):].split("</section>")[0]
    tables = "".join(re.findall(r"<table.*?</table>", without_hover(page), flags=re.DOTALL))
    assert "<script>" not in page.split("<body")[1] and "study" not in tables and "/mnt/" not in tables and 'id="h-sites"' not in page
    busy, waiting = row_of(jobs, "4"), row_of(jobs, "3")
    assert 'title="a &quot;study&quot; of /mnt/x' in waiting and cells(waiting)["user"] == cells(row_of(recent, "1"))["user"] == "alice"  # the viewer's own
    assert busy.startswith('<tr class="job running">') and "2 GPUs" in busy and '>busy</span>' in busy and "href" not in busy
    assert waiting.startswith('<tr class="job waiting">') and cells(waiting)["where"] == "The <far> serverneeds a free GPU" and "next&lt;script&gt;" in waiting
    assert jobs.index(">#4<") < jobs.index(">#3<") and ">#5<" not in page  # running before waiting; the helper is its job here
    over, lost = row_of(recent, "1"), row_of(recent, "2")
    assert '<span class="badge failed">Failed</span>' in over and "The &lt;far&gt; server" in over and "href" not in over
    assert 'title="how is not known"' in lost and ">Ended</span>" in lost
    assert numbers(page) == {"All machines": [3, 1], "gpu-node-1": [2, 0], "The <far> server": [0, 1], "near": [1, 0]}  # "near" is no machine of the pool, and is counted all the same
    assert '<a href="/r/?waits=A+free+GPU#h-queue">1</a> waits for a free GPU' in page and "2 in 24 hours, 1 failed" in recent
    view = app.pool_view  # a machine's line names every job its number counts, one on processors alone too
    machine = view.Machine("near", view.Terms("Near", "alice"), view.State.BUSY, "x", host="n", gpus=4, ours=(view.Holder("4", "q: busy", False),))
    five = tuple(job(str(n), f"q:resume:cpu{n}", "RUNNING", node="n1", submitted=at, started=at) for n in range(40, 44))
    lined = app.index_page(app.replace(backend, pool=lambda: view.Pool((machine,)), other_sites=lambda: [app.OtherSite("near", (*sites[1].jobs, *five))]), "/r/")
    row = lined[lined.index(">Near</a>"):].split("</tr>")[0]
    assert numbers(lined)["Near"] == [5, 0] and row.count('class="title"') == 3 and "and 2 more" in row and "nothing of ours" not in row and row.index("busy") < row.index("cpu40")
    found = app.index_page(backend, "/r/", {"q": ["busy"]})
    assert ">#4<" in found and ">#7<" not in found[found.index('id="h-queue"'):found.index('id="h-recent"')]


def test_the_job_page_says_where_a_placed_job_runs_and_why(tmp_path: Path) -> None:
    lab = site_config.Remote("lab", "r", access=site_config.Access(title="The <lab>"))
    gpu_jobs.write_json(tmp_path / app.pool_view.placed.STATE,
                        {"why": "no `free` GPU <here>", "ask": "much of the credit", "paid_why": "the <paper>"})
    record = {gpu_jobs.PLACED: {"folder": str(tmp_path)}}

    def page(folder_record: dict[str, object] = record, **job: object) -> str:
        fake = Fake("alice")
        backend = app.replace(fake.backend, record=lambda *_a, **_k: folder_record, queue=lambda: [app.replace(queued("7", "alice"), **job)],
                              pool_site=lambda: app.replace(site_config.load(), remotes={"lab": lab}))
        return app.job_page(backend, "7")

    away = page(outside="lab")
    assert ">Runs on<" in away and "The &lt;lab&gt;" in away and "no <code>free</code> GPU &lt;here&gt;" in away
    assert "until the owner says so: much of the credit" in away and "waits for its result: the &lt;paper&gt;" in away
    assert "this machine" in page() and "no machine yet" in page(state="PENDING", node="")
    assert "<dt>Runs on</dt><dd>gpu-node-1<" in page({gpu_jobs.PLACED: {"folder": str(tmp_path / "unreadable")}}) and "<dt>Runs on</dt><dd>gpu-node-1<" in page({})
    driven = {gpu_jobs.OUTSIDE: {"site": "lab", "accelerators": ["M2"]}}
    assert "<dt>Runs on</dt><dd>The &lt;lab&gt;, M2<" in page(driven, outside="lab")


def test_the_job_page_of_a_job_that_is_over_says_why_what_it_asked_and_what_happened(monkeypatch: pytest.MonkeyPatch) -> None:
    at = lambda hour, minute=0: datetime(2026, 10, 19, hour, minute)  # noqa: DTZ001
    row = jobs_view.HistoryRow("8", "p:resume:lid", "p", "alice", "cpu", "FAILED", "1:0", at(9), at(9, 30), at(10), 1800, 0, 2**30, node="gpu-node-1")
    trace = "Traceback (most recent call last):\n  File \"x.py\", line 1\nValueError: no <data>\nsrun: task 0 exited\n"
    gave = [gpu_jobs.Event("8", gpu_jobs.EventAction.GAVE_WAY, "root", int(at(9, m).timestamp() * 1e9), {"how": how, "message": f"m{m}"})
            for m, how in ((31, gpu_jobs.GaveWay.PAUSED), (40, gpu_jobs.GaveWay.RESUMED), (52, gpu_jobs.GaveWay.REQUEUED))]
    record = {gpu_jobs.PLACED: {"folder": "/x"}, "submitted_at": int(at(7).timestamp()), "log": "/a/long_name/x.log", "legs": [],
                  "check": {"command": "bin/run", "exit": 0}}
    monkeypatch.setattr(app.placed, "load_asked", lambda _folder: SimpleNamespace(here=app.placed.Shape("normal", 8, 51200, gpus=1)))

    def page(events: list[gpu_jobs.Event] = gave, start: datetime | None = None, **fields: object) -> str:
        fake = Fake("alice")
        backend = app.replace(fake.backend, queue=list, finished=lambda _j: app.replace(row, start=start, **fields), events=lambda _j: events,
                              record=lambda *_a, **_k: record, log_tail=lambda *_a, **_k: trace)
        return app.job_page(backend, "8")

    over = page()
    assert "`bin/<wbr>run` passed" in over  # the check before queuing wraps at the marks of its paths
    assert '<span class="oneline small" title="ValueError: no &lt;data&gt;">ValueError:<wbr> no &lt;data&gt;</span>' in over
    assert "<dt>Memory asked</dt><dd>53.7 GB<" in over and "<dt>GPUs</dt><dd>1<" in over and "<dt>Partition<" not in over  # its own size, not its driver's
    assert "<summary>Gave way to higher jobs 2 times, last today 09:52</summary>" in over and over.count("Gave way") == 1 and "m40" in over
    assert "Gave way: m31" in page(gave[:1]) and "Gave way to higher jobs" not in page(gave[:1])
    assert "Today 07:00</span><span>Submitted<" in over and "Today 09:00</span><span>Put back in the queue<" in over
    failed = [gpu_jobs.Event("8", gpu_jobs.EventAction.FAILED, "slurm", int(at(hour, 1).timestamp() * 1e9), {}) for hour in (9, 10)]
    told = page(failed)  # the end the agent saw is told once, an earlier run's failure stays
    assert "Today 09:01</span><span>Failed by slurm<" in told and "Today 10:01<" not in told and "Today 10:00</span><span>Failed after" in told
    record["submitted_at"] = int(at(9).timestamp()) - 2
    assert "Put back" not in page() and page().count("<span>Submitted<") == 1
    assert "a/<wbr>long_<wbr>name/<wbr>x.<wbr>log" in over
    assert "oneline" not in page(state="COMPLETED", exit_code="0:0")
    assert [app._why_failed(log) for log in ("fine\nRuntimeError: a\nbye", "CUDA out of memory.\n", "all well\n")] == ["RuntimeError: a", "CUDA out of memory.", ""]
    unknown = app.replace(Fake().backend, queue=list, finished=lambda _j: None, record=lambda *_a, **_k: None)
    status, kind, body = app.handle(unknown, {"PATH_INFO": "/job/999999999", "REQUEST_METHOD": "GET", "SCRIPT_NAME": MOUNT})
    missing = body.decode()
    assert status == "404 Not Found" and kind == app.HTML_TYPE and "There is no job 999999999</strong>" in missing and f'{MOUNT}/./#h-queue">To the queue</a>' in missing


def test_only_an_admin_sees_which_machines_others_have_added() -> None:
    told = [app.private_machines.Private("bob", "lab7<b>", "colab")]
    shown = {admin: app.machines_page(app.replace(Fake("alice").backend, private=lambda: told, is_admin=lambda _, admin=admin: admin)) for admin in (True, False)}
    assert "lab7&lt;b&gt;" in shown[True] and "bob" in shown[True] and "lab7" not in shown[False]


def test_the_machines_page_says_what_is_free_what_is_old_and_what_is_left() -> None:
    fake, view = Fake("alice"), app.pool_view
    assert "No machine is open to you" in app.machines_page(fake.backend)
    at = datetime(2026, 10, 19, 9, 6).timestamp()  # noqa: DTZ001
    unit, terms = view.Spec(gpu=specs.OnGpu("NVIDIA GB10", 2.0, 50.0, 200.0)), view.Terms("box", "everyone")
    far = view.Terms("The <far> one", "alice", ("~/dev/<x>",), date(2026, 11, 1))
    machines = (
        view.Machine("box", terms, view.State.BUSY, "GPU in use", gpus=1, gpu="GB10", unified=True, cores=20, cores_free=13, memory_gb=87.0, memory_free_gb=56.9,
                     spec=unit, ours=tuple(view.Holder(str(n), f"p: <job {n}>", True) for n in range(4)), waiting=16),
        view.Machine("far", far, view.State.SILENT, "No answer", host="lab", gpus=4, gpu="A100", gpu_gb=85.9, cores=96, cores_free=72, others=3,
                     ours=(view.Holder("9", "p: there", False),), note="No answer since 09:20: run `x <y>`", read_at=at))
    offers = (view.Offer("A100", "cuda", 43, 12, 89, 10.0, False, view.Spec(gpu=specs.OnGpu("NVIDIA A100-SXM4-40GB", 1.0, 20.0, 1500.0))), view.Offer("T4", "cuda", 16, 2, 13, 2.0, True))
    account = view.Account("lent", "colab", view.Terms("Lent <it>", "everyone"), offers, 2, 0, True, {"p<b>": 1.25}, 30.0, app.pool_view.Credit(110.0, "units", 0), date(2026, 10, 30), at - 86400, 10.0, "", at)
    waits = app.replace(queued("40", "alice", partition="cpu"), state="PENDING", reason="Resources", node="", gpus=0)
    fake.backend.queue = lambda: [waits, app.replace(waits, job_id="41", reason="JobHeldUser"), app.replace(waits, job_id="42", outside="far")]  # one waits here, one is paused, one works elsewhere
    fake.backend.site = lambda: site_config.parse({"name": "t", "nodes": [{"name": "box", "cpus": 20, "real_memory_mb": 90000}]})
    pool = view.Pool(machines, (account,), ("/x/old.toml is not used: <why>",), ends_warn_days=30, storages=("NAS <b>: 5 GB free",))
    show = lambda **more: app.machines_page(app.replace(fake.backend, pool=lambda: app.replace(pool, **more)), "/r/")  # noqa: E731
    page = show()
    group = lambda page, title: page.split(f"<h2>{title}</h2>")[1].split("</section>")[0]  # noqa: E731
    box, silent, lent = opened(page, "box"), opened(page, "far"), opened(page, "lent")
    assert 'id="box"' in group(page, "Full") and 'id="far"' in group(page, "Not available") and 'id="lent"' in group(page, "Opens when a job asks") and "<h2>Available now" not in page
    assert "Speed for large networks, box = 1<" in page and 'href="/r/specifications#far"' in page and 'href="/r/specifications#lent-A100"' in page
    assert "GPUs free: </span>0 of 1<" in box and '<div class="dup"><dt>GPU memory</dt>' in box and "Cores free: </span>12<" not in lent and "<dt>Cores</dt><dd>12</dd>" in lent  # a kind's cores are not free ones
    full = opened(show(machines=(app.replace(machines[0], label="No core free", gpus_free=1, cores_free=0),)), "box")
    assert "GPUs free: </span>No core free<" in full and "1 of 1" not in full.split("</summary>")[0] and "<dt>GPUs free</dt><dd>1 of 1</dd>" in full and "GPU in use" not in box.split("</summary>")[0]  # said on the line, where the free GPU stands
    assert "13 of 20" in box and "57 of 87 GB" in box and "1.0×" in box and "Everyone" in box and 'state=Queued&amp;machine=box#h-queue">1 job queued</a>' in box and ">1 queued<" in box.split("</summary>")[0] and "<code>gpujobs-submit</code>" in box and "50 ms for large networks, 2.0 ms for small" in box
    assert 'href="/r/job/0"' in box and "&lt;job 2&gt;" in box and "job 3" not in box and "and 1 more" in box
    assert "<code>x &lt;y&gt;</code>" in silent and "last known figures, 2 h 54 min old" in silent and "none can be sent" in silent and "3 GPUs held by others" in silent and "not timed" in silent
    line = silent.split("</summary>")[0]  # what is wrong, and that it goes away soon, is seen without opening the row
    assert "<b>The &lt;far&gt; one</b>" in line and "No answer" in line and "until 1 Nov" in line and 'class="pill soon">goes away 1 Nov 2026, 13 days left' in silent
    assert "far, another cluster (lab)" in silent and "72 of 96" in silent and "gpujobs-submit --site far" in silent and "/job/9" not in silent and "4 × A100" in silent and "4 × 86 GB" in silent
    assert "Only you" in silent and "only projects ~/dev/&lt;x&gt;" in silent
    assert "110.0 units" in lent and "As of today 09:06" in lent and "p&lt;b&gt; 1.2" in lent and lent.index("--accel A100 --spend N") < lent.index("--accel T4")  # the fastest first
    assert "10.0 of it promised to queued jobs, 100.0 free" in lent and "30 Oct 2026" in lent and "in 11 days" in lent and "<b>Lent &lt;it&gt;</b><span class=\"\"><i class=\"dot paid\"></i>paid, 110.0 units left<" in lent and "from our price list" in lent
    assert "<dd>50 h</dd>" in lent and "<dd>10 h</dd>" in lent and "2.5×" in lent  # what is promised to queued jobs is not left
    assert '<p class="muted small">NAS &lt;b&gt;: 5 GB free</p>' in page and "/x/old.toml is not used: &lt;why&gt;" in page
    assert "At the rate of" not in page and "Jobs that use it" not in page and "at most 2 at once" in page and "you lend the account to" not in page
    shared = show(accounts=(app.replace(account, open_here=1, open_lent=1, offers=(offers[0], app.replace(offers[1], lent=("<sam>",)))),))
    line, more = opened(shared, "lent-T4").split("</summary>")[:2]
    assert "<small>1 open</small>" in line and "sam" not in line and "1 open</span> for &lt;sam&gt;" in more and 'id="lent"' in group(shared, "Full")  # both places are taken
    asked = opened(show(accounts=(app.replace(account, open_here=1, asked_here=1),)), "lent")
    assert "at most 2 at once; 1 asked for" in asked and '<b class="num">0</b>' in asked  # the service has not given it
    assert '<b class="num">2</b><span class="meta">at most 2 at once; 1 of them for people you lend the account to' in shared
    spent = app.replace(account, lasts_days=9.4, rate_days=7.0, spenders=(view.Spender(view.Holder("7", "p: <b>", True), 2.25, "it is <faster>", "the paper"),))
    spending = show(accounts=(spent,))
    assert "At the rate of the last 7 days it lasts 9 days." in spending and 'href="/r/job/7"' in spending and "p:<wbr> &lt;b&gt;" in spending
    assert "2.2 units used" in spending and "it is &lt;faster&gt;" in spending and "waits for its result: the paper" in spending
    assert "At the rate of" not in show(accounts=(app.replace(spent, lasts_days=11.5),))  # it renews before that
    dated = show(accounts=(app.replace(spent, lasts_days=11.5, renews=None, lapses=date(2026, 10, 29)),))  # nor when it expires before that
    assert "At the rate of" not in dated and "Credit expires" in dated and "in 10 days" in dated and "Credit expires" not in lent
    line = app._account_line(app.replace(account, lapses=date(2026, 10, 29)), [], 0, "")  # the Queue page's
    assert "expires 29 Oct" in str(line) and "renews" not in str(line)
    assert "it lasts under 1 day." in show(accounts=(app.replace(spent, lasts_days=0.3, spenders=()),))
    broken = app.replace(account, failure="No answer since 09:20: sign in", promised=None, promised_why="slurm is silent")
    page = show(accounts=(broken, app.replace(broken, name="new", credit=None, read_at=None, failure="")))
    first, new = opened(page, "lent"), opened(page, "new")
    assert "sign in" in first and '<span class="warns">No answer</span>' in first and "110.0 units" in first and "slurm is silent" in first and " h</dd>" not in first  # no hours to buy while it does not answer
    assert "Being asked now" in new and "not known" in new and " data-soon" in page
    assert 'id="box"' in group(show(machines=(app.replace(machines[0], state=view.State.FREE, label="GPU free"),)), "Available now")
    given = app.replace(account, name="gift", terms=view.Terms("Gift (<slow> to start)", "everyone"), offers=(view.Offer("T4x2", "cuda", 16, 4, 33, 1.0, False, count=2),), credit=app.pool_view.Credit(29.0, "hours", 0, free=True))
    theirs = opened(show(accounts=(app.replace(account, name="hpc", kind="cluster", renews=None),)), "hpc")
    assert "Jobs there now" in theirs and "Credit renews" not in theirs
    page = show(accounts=(given, app.replace(given, name="open", credit=app.pool_view.Credit(float("inf"), "hours", 0, free=True))))
    gift, unlimited = opened(page, "gift"), opened(page, "open")  # one kind of machine: one row tells of the service and of it
    assert "<b>Gift</b>" in gift.split("</summary>")[0] and "<dd>&lt;slow&gt; to start</dd>" in gift and gift.count("<details") == 1 and "dot paid" not in page
    assert "free of charge" in gift and "2 × 16 GB" in gift and "<dd>19 h</dd>" in gift and "Credit renews" in gift and "an hour (" not in page
    assert unlimited.count("no limit") == 2 and "Credit renews" not in unlimited and "inf" not in unlimited
    assert "Jobs that use it" not in show(accounts=(app.replace(given, spenders=spent.spenders, lasts_days=3.0),))
    unread = view.Machine("new", view.Terms("new", "everyone"), view.State.UNREAD, "Not read yet", host="n")
    page = show(machines=(unread,), accounts=())
    assert "no GPU" not in page and "Not read yet" in opened(page, "new").split("</summary>")[0] and " data-soon" in page  # what it has is not known
    for lends, shown in ((True, "none for jobs"), (False, ">none<")):  # a lent computer's own GPU is not ours to deny
        page = show(machines=(view.Machine("pc", terms, view.State.FREE, "Free", lent=lends, cores=8),), accounts=())
        assert shown in page and "no GPU" in page
    assert "nobody has told us; the balance last went up yesterday 09:06" in show(accounts=(app.replace(account, renews=None),))
    old = app.replace(machines[0], state=view.State.OLD, label="Being asked", host="n", read_at=at - 864000)
    for more, shown in (({"old": True}, "not known"), ({"promised": None, "promised_why": "slurm is silent"}, "not known"), ({"promised": 110.0}, "none free")):
        page = show(machines=(old,), accounts=(app.replace(account, **more),))
        assert 'id="box"' in group(page, "Not available") and "last known figures, 10 d 2 h old" in page and f"<dt>Credit lasts</dt><dd>{shown}</dd>" in page  # old news, or credit that may be spoken for
    assert "the site file cannot be read" in app.machines_page(app.replace(fake.backend, pool=lambda: None))


def opened(page: str, anchor: str) -> str:
    """Everything one row of Machines or Specifications tells, up to its own end."""
    text, depth = page[page.index(f'id="{anchor}"') - 1:], 1
    for found in re.finditer(r"<details|</details>", text):
        depth += 1 if found[0] == "<details" else -1
        if depth == 0:
            return "<details " + text[:found.end()]
    raise AssertionError(anchor)


def test_the_queue_page_has_every_machine_and_says_where_each_job_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Seen by the owner: the page still had this slurm's machines alone, and a job on a machine that calls here read "on" the node it waits at."""
    fake, view = Fake("bob"), app.pool_view
    tpu = site_config.Accelerator("v9", site_config.Runs("xla"), 8, 64.0)  # the word of older tables
    mac = site_config.Outside(site_config.OutsideKind.PULL, (tpu,), access=site_config.Access(title="Mac <b>"))
    site = app.replace(gpu_jobs.load_site(), outside={"mac": mac})
    jobs = [queued("7", "alice"), app.replace(queued("8", "bob"), name="p:resume:lid", gpus=0, outside="mac"), app.replace(queued("9", "bob"), name="p:resume:cores", gpus=0),
            app.replace(queued("11", "bob"), state="PENDING", reason="Resources", node="", outside="lab"), app.replace(queued("12", "bob"), state="PENDING", reason="Priority", node="", outside="lent")]
    machines = (
        view.Machine("gpu-node-1", view.Terms("Our DGX", "everyone"), view.State.BUSY, "GPU in use", gpus=1, gpu="GB10", cores=20, cores_free=7, memory_gb=87.0, memory_free_gb=38.7),
        view.Machine("far", view.Terms("Far", "alice"), view.State.SILENT, "No answer", host="f", gpus=4, gpu="A100", others=3, ours=(view.Holder("5", "p: <there>", False),), note="No answer: `x`"),
        view.Machine("lab", view.Terms("Lab", "alice"), view.State.FREE, "Free", host="l", cores=8, cores_free=8),
        view.Machine("mac", view.Terms("Mac <b>", "alice"), view.State.BUSY, "GPU in use", accel="M2", gpus=1, gpu="M2", cores=10,
                     ours=(view.Holder("50", "p: gj-8-1.host", False),)))
    offers = (view.Offer("A100", "cuda", 43, 12, 89, 10.0, False), view.Offer("T4", "cuda", 16, 2, 13, 2.0, True, count=2), view.Offer("CPU", site_config.Runs.CPU, 0, 2, 13, 0.1, True))
    account = view.Account("lent", "colab", view.Terms("Colab", "everyone"), offers, 2, 0, credit=view.Credit(110.0, "units", 0), promised=10.0, renews=date(2026, 10, 30), open_lent=1)
    node = {"name": "gpu-node-1", "here": 1, "comment": "available_mb=90000;total_mb=120000;cores=20;cores_busy=9.8;gpu_procs=1;gpu_leases=0;gpu_watts=77",
            "cpus": 20, "cpus_used": 13, "mem_mb": 83000, "mem_used_mb": 37200, "gpus": 1, "gpus_used": 1, "shards": 0, "shards_used": 0}
    backend = app.replace(fake.backend, pool=lambda: view.Pool(machines, (account,)), pool_site=lambda: site, queue=lambda: jobs, node_capacity=lambda: [node],
                          record=lambda job_id, **_: {gpu_jobs.OUTSIDE: {"site": "mac", "accelerators": ["M2"]}} if job_id == "8" else {})
    page = app.index_page(backend, "/r/")
    assert "Whole cluster" not in page and "This machine" not in page
    table = page[page.index('id="h-pool"'):page.index('id="h-queue"')]
    ours, far, lab, there, colab = sorted((row for row in table.split('<td class="lead"')[1:] if "All machines" not in row), key=lambda row: next(i for i, t in enumerate(("Our DGX", ">Far<", ">Lab<", "Mac &lt;b", "Colab")) if t in row))
    assert "gj-8" not in page  # the job there that serves job 8 is told of as job 8
    assert "1 of ours waits" in lab and "nothing of ours" not in lab
    assert "0 of 0" not in table  # a figure nobody has is not shown
    assert "Our DGX" in ours and "13 of 20 cores held, 49% really busy" in ours and "39.0 of 120.0 GB held" in ours  # their use is not measured: a mark, no third part
    assert ours.index('href="/r/job/7"') < ours.index('href="/r/job/9"') and "/job/8" not in ours  # the GPU's first; not the one that only drives the Mac
    assert "p:<wbr> &lt;there&gt;" in far and "no answer: our job is there" in far and "<summary>why</summary><p><code>x</code></p>" in far
    assert "by others" not in far and "A100" not in far  # one line for a machine that does not answer, the reason behind a click
    assert "Mac &lt;b&gt;" in there and 'href="/r/job/8"' in there and 'href="/r/machines#mac"' in there
    assert "who may use them, and what they cost →" in page
    assert "Opens for a job" in colab and "1 machine open, credit left: 100.0 units, renews 30 Oct<" in colab and "T4 or A100<" in colab and "1 for people you lend the account to" in colab
    assert "1 of ours waits" in colab and numbers(page) == {"All machines": [3, 2], "Our DGX": [2, 0], "Far": ["—", "—"], "Lab": [0, 1], "Mac <b>": [1, 0], "Colab": [0, 1]}
    assert 'href="/r/?state=Running&amp;machine=Our+DGX#h-queue">2</a>' in ours
    asked_for = app.replace(backend, pool=lambda: view.Pool(machines, (app.replace(account, open_here=1, open_lent=0),)))
    asked_for = app.index_page(asked_for, "/r/")
    assert "Queued there</span>" in asked_for and "1 asked for, credit left" in asked_for and "machine open" not in asked_for  # nothing of ours is open yet
    queue = page[page.index('id="h-queue"'):]
    assert [cells(row_of(queue, i))["where"] for i in ("7", "8", "9")] == ["gpu-node-1", "Mac <b>", "gpu-node-1"]
    driving = row_of(queue, "8")  # one row for the job and the machine it drives, telling of the job, not of its driver
    assert cells(driving)["runs"] == "GPU" and cells(driving)["num res cores"] == cells(driving)["num res memory"] == "—"
    on_tpu = app.replace(backend, record=lambda job_id, **_: {gpu_jobs.OUTSIDE: {"site": "mac", "accelerators": ["v9"]}} if job_id == "8" else {}, site=lambda: site)
    assert cells(row_of(app.index_page(on_tpu, "/r/"), "8"))["runs"] == "TPU"
    on_cores = app.replace(backend, record=lambda job_id, **_: {gpu_jobs.OUTSIDE: {"site": "lab", "accelerators": ["cores"]}} if job_id == "8" else {})
    assert cells(row_of(app.index_page(on_cores, "/r/"), "8"))["runs"] == "CPU"  # another slurm asked for processors alone
    with monkeypatch.context() as patch:
        patch.setattr(app.placed, "load_asked", lambda _folder: SimpleNamespace(here=app.placed.Shape("normal", 8, 51200, gpus=1, shards=2)))
        folder = {gpu_jobs.PLACED: {"folder": "/x"}}
        placed = app.replace(backend, record=lambda job_id, **_: folder if job_id == "8" else {})
        told = [cells(row_of(app.index_page(placed, "/r/"), "8"))]
        over = jobs_view.HistoryRow("8", "p:resume:lid", "p", "bob", "cpu", "COMPLETED", "0:0", None, datetime(2026, 10, 19, 9), datetime(2026, 10, 19, 10), 3600, 0, 2**30, 2**20, "gpu-node-1", cpus=1, cpu_s=1.0)  # noqa: DTZ001
        for legs, start in (([{"outside": "mac"}], over.start), ([], None)):  # it ran there; it was cancelled before it had a machine
            done = app.replace(backend, queue=list, history=lambda *_, start=start: [app.replace(over, start=start)], record=lambda *_a, legs=legs, **_k: {**folder, "legs": legs})
            told.append(cells(row_of(app.index_page(done, "/r/"), "8")))
    assert [(row["runs"], row["num res cores"], row["num res memory"]) for row in told] == [(gpu, "8 asked", "53.7 GB asked") for gpu in ("GPU", "GPU", "part of a GPU")]  # its own size, never its driver's; a whole GPU on that machine
    shares = app.replace(backend, record=lambda *_a, **_k: {"gpus": 1, "shards": 2})
    assert "<dt>GPUs</dt><dd>part of a GPU</dd>" in app.job_page(shares, "7")  # as the lists say it
    ended = jobs_view.HistoryRow("8", "p:resume:lid", "p", "bob", "cpu", "COMPLETED", "0:0", None, datetime(2026, 10, 19, 9), datetime(2026, 10, 19, 10), 3600, 0, None, node="gpu-node-1")  # noqa: DTZ001
    done = app.replace(backend, queue=list, history=lambda *_: [ended], finished=lambda _: ended, record=lambda *_a, **_k: {"legs": [{"outside": "mac"}], gpu_jobs.OUTSIDE: {"site": "mac", "accelerators": ["M2"]}})
    finished = [app.index_page(app.replace(done, queue=queue), "/r/").split('id="h-recent"')[1] for queue in (list, lambda: jobs)]
    assert ">#8<" in finished[0] and ">#8<" not in finished[1]  # ended since the queue was read: told of once
    asked: list[object] = []
    app.history_page(app.replace(done, history=lambda *a: asked.append(a[:2]) or []), {"since": ["2026-10-17"], "until": ["2026-10-18"]})
    assert asked == [("2026-10-15T00:00:00", None)]  # as long a time before is compared; and up to now, or one pushed out that day and run again since counts on both days
    assert cells(row_of(app.history_page(done, {}), "8"))["where"] == "Mac <b>" and "<dt>Ran on</dt><dd>Mac &lt;b&gt;, M2<" in app.job_page(done, "8")
    other = app.replace(backend, viewer=lambda: "alice", site=lambda: gpu_jobs.load_site())  # her own machine has the same name; his is private to him
    page = app.index_page(other, "/r/")
    assert "/job/8" not in page[page.index('id="h-pool"'):page.index('id="h-queue"')] and '<span class="place">a machine only bob may use</span>' in page
    told = app.history_page(app.replace(done, viewer=other.viewer, site=other.site, pool=lambda: None), {}) + app.job_page(app.replace(done, viewer=other.viewer, site=other.site), "8")
    assert "Mac &lt;" not in told and told.count("a machine only bob may use") >= 4 and "mac" not in {r["outside"] for r in app.job_rows(other)}
    page = app.index_page(app.replace(other, site=lambda: site), "/r/")  # the site file names it, and each user has an account of their own there
    assert "/job/8" not in page[page.index('id="h-pool"'):page.index('id="h-queue"')] and '<span class="place">Mac &lt;b&gt;</span>' in page
    monkeypatch.setattr(gpu_jobs, "hostnames", lambda nodes: ["gpu-node-1", "gpu-node-2"] if nodes == "gpu-node-[1-2]" else [nodes])
    page = app.index_page(app.replace(backend, queue=lambda: [app.replace(jobs[0], node="gpu-node-[1-2]")]), "/r/")
    assert "/job/7" in page[page.index('id="h-pool"'):page.index('id="h-queue"')]  # a job on two nodes is on each
    lent = app.replace(other, queue=lambda: [app.replace(jobs[1], outside=f"mac{app.borrowed.AT}alice")])
    page = app.index_page(lent, "/r/")
    assert "/job/8" in page[page.index('id="h-pool"'):page.index('id="h-queue"')]  # the owner sees who works on what she lends
    free = app.replace(backend, queue=lambda: jobs[1:2], node_capacity=lambda: [node | {"gpus_used": 0}],
                       pool=lambda: view.Pool((app.replace(machines[0], gpus_free=1), *machines[1:]), (account,)))
    alone = app.index_page(free)
    assert "<span>free</span>" in alone and numbers(alone)["Mac <b>"] == [1, 0] and numbers(alone)["Our DGX"] == [0, 0]


@pytest.mark.parametrize(("change", "state"), [
    ({}, "Opens for a job"), ({"open_here": 1, "open_lent": 1}, "In use"), ({"promised": 110.0}, "Credit used up"), ({"old": True}, "Being asked"),
    ({"credit": None}, "Not read yet"), ({"failure": "x"}, "No answer"), ({"promised": None}, "Opens for a job")])
def test_whether_an_account_opens_a_machine_now(change: dict[str, object], state: str) -> None:
    view = app.pool_view
    account = view.Account("a", "colab", view.Terms("A", "everyone"), (), 2, 0, credit=view.Credit(110.0, "units", 0), promised=0.0)
    assert app.replace(account, **change).now[1] == state


def test_the_page_starts_a_reading_and_never_waits_for_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    site = app.replace(site_config.load(), remotes={"far": site_config.Remote("box", "sync", access=site_config.Access(ends=date(2027, 1, 11))), "fetch": site_config.Remote("box", "s", submit_command="")})
    monkeypatch.setattr(app, "_site", lambda: site)
    monkeypatch.setattr(app.sites_view, "read", lambda *_a, **_k: pytest.fail("the page asked a site itself"))
    started, settled = [], []
    monkeypatch.setattr(app.sites_view, "start_refresh", lambda s, **kw: started.append((s, kw)))
    monkeypatch.setattr(app.measuring, "start_settle", settled.append)
    assert [s.name for s in app._other_sites()] == ["far"] and started == [(site, {})]
    assert "far" in {m.name for m in app._pool().machines} and started[1:] == [(site, {"accounts": True})] and len(settled) == 1

    def full(_site: object, **_: object) -> None:
        raise OSError("no more processes")

    monkeypatch.setattr(app.sites_view, "start_refresh", full)
    assert [s.name for s in app._other_sites()] == ["far"]  # the page is drawn all the same


def test_the_specifications_page_says_what_each_machine_is_and_how_fast_and_never_guesses() -> None:
    fake, view = Fake("alice"), app.pool_view
    everyone = view.Terms("Our <box>", "everyone")

    def spec(record: specs.Record, **more: object) -> app.pool_view.Spec:
        return view.Spec(**{"facts": record.facts, "gpu": record.gpu, "cores": record.cores, "copy_gb_s": record.copy_gb_s, "own": record, **more})

    base = a_record("box", card=gpu_jobs.Card("NVIDIA GB10", None, "580.1"), spread=1.4)
    big = a_record("colab@A100", card=gpu_jobs.Card("NVIDIA A100-SXM4-40GB", 43.0, "620"), gpu=specs.OnGpu("NVIDIA A100-SXM4-40GB", 1.7, 17.5, 1500.0),
                   cores=specs.OnCores(2, 40.0, {}))
    clock = app.replace(base.facts, cores=(specs.CoreKind(48, 96, "Xeon <9>", 2.8, base=True),), cards=())
    machines = (
        view.Machine("box", everyone, view.State.BUSY, "GPU in use", gpus=1, gpu="GB10", unified=True, cores=20, memory_gb=87.0, spec=spec(base)),
        view.Machine("twin", view.Terms("Twin", "alice"), view.State.BUSY, "x", host="t", gpus=1, gpu="GB10", unified=True, cores=20, memory_gb=117.0,
                     spec=spec(base, own=None, gpu_on="Our <box>", cores_on="Our <box>")),
        view.Machine("far", view.Terms("Far", "alice"), view.State.BUSY, "x", host="f", gpus=4, gpu="A100", gpu_gb=85.9, cores=96, memory_gb=257.0,
                     spec=view.Spec(facts=clock, note="waits in line to be timed (job 7 there)")),
        view.Machine("pc", view.Terms("Laptop", "everyone"), view.State.FREE, "Free", lent=True, cores=8, memory_gb=12.0,
                     spec=spec(base, gpu=None, facts=app.replace(base.facts, cards=(), other_gpu="Arc <G>", cores=(specs.CoreKind(6, 12, "Kept", 5.0), *base.facts.cores)))))
    offers = (view.Offer("A100", "cuda", 43, 12, 89, 10.0, False, spec(big)), view.Offer("T4", "cuda", 16, 2, 13, 2.0, True))
    account = view.Account("lent", "colab", view.Terms("Colab", "everyone"), offers, 2, 0)
    show = lambda by="", machines=machines, accounts=(account,): app.specifications_page(  # noqa: E731
        app.replace(fake.backend, pool=lambda: view.Pool(tuple(machines), tuple(accounts))), {"by": [by]} if by else {}, "/r/")
    order = lambda page: re.findall(r'data-key="row-([^"]+)"', page)  # noqa: E731
    line = lambda page, one: opened(page, one).split("</summary>")[0]  # noqa: E731
    page = show()
    assert order(page) == ["lent-A100", "box", "twin", "far", "lent-T4", "pc"]  # the fastest first; not timed, then without a GPU
    below = page[page.index('class="unfigured"'):]  # no figure for the measure: behind one closed line, each still a row
    assert "<span>No figure: " in below and order(below) == ["far", "lent-T4", "pc"] and '<details class="unfigured" data-key="unfigured">' in page
    assert order(show("cores")) == ["box", "twin", "pc", "lent-A100", "far", "lent-T4"] and order(show("memory"))[:4] == ["twin", "box", "far", "lent-A100"] and show("<x>") == page
    assert "Speed of a training step, Our &lt;box&gt; = 1; pale: from a machine with the same parts" in page and "Memory one GPU has for a job" in show("memory") and "117 GB</b>" in line(show("memory"), "twin") and "4 × 86 GB</b>" in line(show("memory"), "far")
    assert '?by=small" aria-current="true"' in show("small") and "Small networks</a>" in show("small")
    box, twin, far, laptop, paid = (opened(page, one) for one in ("box", "twin", "far", "pc", "lent-A100"))
    assert '<b class="num">1.0×</b>' in line(page, "box") and "GB10, shared memory" in box and "memory speed 200 of 273 GB/s" in box and "20 threads, up to 3.0 GHz" in box and "87 GB" in box and "speed 90 GB/s" in box
    assert "gauge pale" in line(page, "twin") and "gauge pale" not in line(page, "box") and "117 GB" in twin and "no: figures of Our &lt;box&gt;" in twin and "2001" not in twin
    assert "not timed" in line(page, "far") and "<svg" not in far and "4 × A100, 86 GB each" in far and "96 threads, 2.8 GHz" in far and "48 × Xeon &lt;9&gt;, 2.8 GHz" in far and "job 7 there" in far and "not yet" in far and "Published" not in far
    assert "no GPU" in line(page, "pc") and "none for jobs" in laptop and "not timed" not in laptop and "1.0×" in line(show("cores"), "pc") and ", up to 3.0 GHz" in laptop  # the cores it lends, not the faster ones it keeps
    assert "2.9×" in line(page, "lent-A100") and "(paid)" in line(page, "lent-A100") and "series c2" in line(page, "lent-A100") and "series c1" in line(page, "box") and 'width="100.0"' in line(page, "lent-A100") and 'width="35.0"' in line(page, "box")  # the fastest fills its bar
    assert "Small networks: 1.2× Our &lt;box&gt;, 1.7 ms<" in paid and "Without a GPU on 2 threads: 0.5× Our &lt;box&gt;" in paid and "costs 10 credit units an hour" in paid and "memory speed 1,500 of 1,555 GB/s" in paid
    assert "4 × Fast, 3.0 GHz, 40 ms a step alone" in box and "50.0 ms<" in box and "100 GB in the whole machine" in box
    assert "9 Sep 2001" in box and "PyTorch 2.15.0+cu132, driver 580.1" in box and "rounds differed by up to 40%" in box
    assert '<a href="https://docs.nvidia.com/dgx/dgx-spark/hardware.html">273 GB/s</a>' in box and ">57 tokens/s</a>" in box
    untimed = app.SpecRow("a", "a", "", view.Spec(facts=app.replace(base.facts, cards=(gpu_jobs.Card("Tesla T4", 16.0, "1"),))), 1, "T4", 16.0, False, 2, 13.0)
    assert app._gpu_memory_speed(untimed) == "memory speed up to 320 GB/s" and app._gpu_memory_speed(app.replace(untimed, gpus=0)) == ""
    assert "12 at once, 820,000 weights each" in page and "240 at once, 5,300 weights each" in page
    new = opened(show(machines=(view.Machine("new", view.Terms("new", "alice"), view.State.UNREAD, "Not read yet", host="n"),)), "new")
    assert "not read yet" in new and "none for jobs" not in new and "not timed" not in new  # what it has is not known
    assert "step, Colab A100 = 1<" in show(machines=())  # somebody who has an account and no machine
    plain = app.replace(base.facts, cores=(specs.CoreKind(4, 4, "Fast", 3.0),))  # one of several machines there; its cores have one thread each
    assert "20 cores" in show(machines=(app.replace(machines[0], spec=app.replace(machines[0].spec, facts=plain)),))
    apart = (app.replace(machines[0], spec=app.replace(machines[0].spec, cores=None)), machines[3])
    assert "Our &lt;box&gt; = 1<" in show(machines=apart) and "Laptop = 1<" in show("cores", machines=apart)
    assert "No machine is open to you" in show(machines=(), accounts=())


def queue_page(*jobs: gpu_jobs.QueuedJob, fake: Fake | None = None, query: str = "", **backend: object) -> str:
    """The queue page of a made-up queue, without the bars' drawings."""
    fake = fake or Fake()
    backend.setdefault("pool", lambda: None)  # this machine alone, as the live slurm says it
    fake.application = app.make_application(app.replace(fake.backend, queue=lambda: list(jobs), **backend))
    return re.sub(r"<svg.*?</svg>", "", call(fake, "/" + query)[1], flags=re.DOTALL)


def numbers(page: str) -> dict[str, list[int | str]]:
    """How many run, are paused (where any is) and are queued on each machine: the desktop's table, after checking that a phone is told the same."""
    def read(text: str) -> int | str:
        return int(text) if text.isdigit() else text

    def plain(text: str) -> str:
        return html.unescape(re.sub(r"<[^>]+>", "", text)).strip()

    table = page[page.index('<table class="machines'):].split("</table>")[0]
    wide = {plain(re.search(r'class="title"[^>]*>(.*?)</|class="lead">(All machines)<', row)[0].partition(">")[2].removesuffix("</").removesuffix("<")):
            [read(plain(n)) for n in re.findall(r'<td class="count[^"]*">(.*?)</td>', row)] for row in re.findall(r"<tr(?:(?!class=\"part).)*?</tr>", table.split("</thead>")[1], flags=re.DOTALL)
            if 'class="lead"' in row}
    board = page[page.index('class="card board'):].split("</section>")[0]
    phone = {plain(re.sub(r"<small>.*?</small>", "", name)): [read(n) for n in re.findall(r'<span class="n[^"]*">([^<]+)<', rest)]
             for name, rest in re.findall(r'<span class="who-row">(.*?)</span>(.*?)</(?:a|div)>', board, flags=re.DOTALL)}
    assert phone == {name: told for name, told in wide.items() if name in phone} and all(not any(told) for name, told in wide.items() if name not in phone)
    for column, total in enumerate(wide["All machines"]):
        assert total == sum(told[column] for name, told in wide.items() if name != "All machines" and told[column] != "—")
    return wide


def row_of(page: str, job_id: str) -> str:
    """The row of a job, in either table of the queue page."""
    return next(row for row in re.findall(r'<tr class="job .*?</tr>', page, flags=re.DOTALL) if f">#{job_id}<" in row)


def without_hover(page: str) -> str:
    return re.sub(r' title="[^"]*"', "", page)


def cells(row: str) -> dict[str, str]:
    """A row's cells by their class, as they read."""
    return {css: html.unescape(re.sub(r"<[^>]+>", "", text)) for css, text in re.findall(r'<td class="([^"]*)"[^>]*>(.*?)</td>', row, flags=re.DOTALL)}


def test_every_job_is_counted_once_and_its_row_gives_the_reason_it_is_counted_under() -> None:
    def idle() -> dict[str, int]:  # slurm has given nothing to any job
        return {"cpus": 20, "cpus_used": 0, "mem_mb": 102400, "mem_used_mb": 0, "gpus": 1, "gpus_used": 0, "nodes": 1, "here": 1}

    empty = queue_page(card=lambda: None, machine=dict, capacity=idle)
    assert numbers(empty) == {"All machines": [0, 0], "This machine": [0, 0]} and "Nothing queued" in empty and "No jobs: This machine" in empty
    assert "What the" not in empty and "why-list" not in empty and "Last finished: none in 24 hours" in empty  # no empty box
    no_core = queue_page(card=lambda: None, machine=dict, capacity=lambda: idle() | {"cpus_used": idle()["cpus"]})
    assert "Busy" in no_core and "Busy" not in empty  # a free GPU alone starts no job
    assert "This machine" in empty and "Other slurm clusters" not in empty and "Part-time machines" not in empty
    assert "held by others" in queue_page(capacity=idle)  # nothing of ours, yet the card is held

    gpu = app.replace(queued("8", "alice"), state="PENDING", reason="Resources", node="")
    cores = app.replace(gpu, job_id="9", gpus=0, cpus=16)
    held = app.replace(cores, reason="JobHeldAdmin")
    jobs = (queued("7", "alice"), gpu, cores, app.replace(cores, job_id="10", cpus=2), app.replace(queued("20", "alice"), state="SUSPENDED"), app.replace(held, job_id="11"),
            app.replace(held, job_id="12"), app.replace(cores, job_id="13", reason="Priority"), app.replace(gpu, job_id="14", reason="Dependency", dependency="after:8"),
            app.replace(cores, job_id="15", reason="Dependency", dependency="afterok:7"), app.replace(cores, job_id="16", nowhere=True),
            app.replace(gpu, job_id="17", reason="Nodes required for job are DOWN, DRAINED or reserved for jobs in higher priority partitions"),
            app.replace(cores, job_id="18", reason="ReqNodeNotAvail"), app.replace(held, job_id="19"),
            app.replace(held, job_id="21", dependency="afterok:7(unfulfilled)"), app.replace(cores, job_id="22", reason="JobHeldUser", nowhere=True),
            app.replace(cores, job_id="23", state="RUNNING", reason="None", nowhere=True))
    events = [gpu_jobs.Event("12", gpu_jobs.EventAction.URGENT_HOLD, "root", 1, {"urgent": "check"}),
              gpu_jobs.Event("19", gpu_jobs.EventAction.GAVE_WAY, "root", 2, {"how": gpu_jobs.GaveWay.HELD, "message": "keeps room"})]
    events.append(app.replace(events[1], job="21"))  # held for a moment, it still waits for that job
    row = {"name": "gpu-node-1", "here": 1, "comment": "", "cpus": 20, "cpus_used": 8, "mem_mb": 102400, "mem_used_mb": 0, "gpus": 1, "gpus_used": 1, "shards": 0, "shards_used": 0}
    more = {"events": lambda _j: events, "node_capacity": lambda: [row]}
    page = queue_page(*jobs, **more)
    assert numbers(page) == {"All machines": [2, 3, 12], "No machine yet": [0, 1, 1], "This machine": [2, 2, 11]}
    places = {i: cells(row_of(page, i)) for i in map(str, range(7, 24))}
    why = {i: row["where"].removeprefix("gpu-node-1").removeprefix("Not known").removeprefix("No machine yet") for i, row in places.items()}
    assert (why["20"], why["11"], places["12"]["state"], places["19"]["state"]) == ("makes way for higher work", "by an admin", "Queued", "Queued")  # held for a moment: queued
    reasons = {"Free cores or memory": ["9", "10", "12", "13", "16", "19"], "A free GPU": ["8", "14", "17"], "Another job to finish": ["15", "21"], "Another reason": ["18"]}
    said = {"Free cores or memory": "needs free cores or memory", "A free GPU": "needs a free GPU", "Another job to finish": "after train", "Another reason": "needs a machine that can take it"}
    listed = {html.unescape(cause): (int(count), re.findall(r'jobid">#(\d+)<', inside))
              for cause, count, inside in re.findall(r"<summary><span>([^<]+)</span><b>(\d+)</b></summary><ul>(.*?)</ul>", page, flags=re.DOTALL)}
    assert listed == {cause: (len(ids), sorted(ids, key=int)) for cause, ids in reasons.items()} and "What the 12 queued jobs wait for" in page
    for cause, ids in reasons.items():
        assert {why[i].replace("\xa0", " ") for i in ids} == {said[cause]}, cause
        chosen = queue_page(*jobs, query=f"?waits={cause.replace(' ', '+')}", **more)  # where the desktop's number leads
        assert re.findall(r'jobid">#(\d+)<', chosen[chosen.index('id="h-queue"'):chosen.index('id="h-recent"')].split("</table>")[0]) == sorted(ids, key=int)
    hover = {i: row_of(page, i) for i in ("9", "10", "13", "16")}
    assert "needs free cores\n" in hover["9"] and "needs free memory\n" in hover["10"] and "other jobs go first" in hover["13"] and "can start on: the first that can take it" in hover["16"]
    behind = app.job_page(app.replace(Fake().backend, queue=lambda: list(jobs), events=lambda _j: events), "13")
    assert "needs free cores or memory; queued behind" in behind  # the job's own page begins with the row's reason
    alone = app.job_page(app.replace(Fake().backend, queue=lambda: [jobs[6]], events=lambda _j: events), "12")
    assert "Held by admin" not in alone and "that urgent work (check) pushed out" in alone

    machine = app.pool_view.Machine("gpu-node-1", app.pool_view.Terms("Our DGX", "everyone"), app.pool_view.State.SILENT, "No answer",
                                    note="No answer since 09:12: <x>")
    page = queue_page(pool=lambda: app.pool_view.Pool((machine,)))
    row = page[page.index('<tr class="silent">'):].split("</tr>")[0]
    assert numbers(page) == {"All machines": [0, 0], "Our DGX": ["—", "—"]} and "<small>no answer since 09:12</small>" in page and "No jobs:" not in page  # never a 0
    assert "<span>no answer since 09:12</span>" in row and "&lt;x&gt;" in row.split("<summary>why</summary>")[1] and "<x>" not in page
    assert "badge failed" not in row and "This machine" not in page  # nothing of ours is there: no red
    assert "Our machines" in page and "Other slurm clusters" not in page and "Services and other computers" not in page  # the only one there is


def test_the_columns_keys_and_sentences_follow_from_the_machines_the_site_has(monkeypatch: pytest.MonkeyPatch) -> None:
    small = {"cpus": 8, "cpus_used": 0, "mem_mb": 32000, "mem_used_mb": 0, "gpus": 0, "gpus_used": 0, "nodes": 1, "here": 1}
    bare = queue_page(card=lambda: None, machine=dict, capacity=lambda: small)  # one machine, no GPU, nothing lent or rented
    table = bare[bare.index('<table class="machines'):].split("</table>")[0]
    assert '<table class="machines no-gpu">' in bare and ">GPU<" not in table and 'colspan="6"' in table
    assert 'class="key free"' in bare and 'class="key other"' not in bare and 'class="key mark"' not in bare  # only what is drawn
    assert "who may use them →" in bare and "A job submitted with slurm/submit.py appears here." in bare and "GPU takes" not in bare

    view, names = app.pool_view, [f"n{i}" for i in range(12)]
    machines = tuple(view.Machine(n, view.Terms(n, "everyone"), view.State.FREE, "Free", gpus=8, gpus_free=0 if n == "n0" else 8, gpu="A100") for n in names)
    rows = [{"name": n, "here": 0, "comment": "", "cpus": 64, "cpus_used": 0, "mem_mb": 512000, "mem_used_mb": 0, "gpus": 8,
             "gpus_used": 8 if n == "n0" else 0, "shards": 0, "shards_used": 0} for n in names]
    asked, read = [], []
    monkeypatch.setattr(gpu_jobs, "hostnames", lambda nodes: asked.append(nodes) or names)
    job = app.replace(queued("7", "alice"), node="n[0-11]", gpus=8)
    big = queue_page(job, pool=lambda: view.Pool(machines), node_capacity=lambda: read.append(1) or rows)
    assert numbers(big)["n0"] == [1, 0] and numbers(big)["n1"] == [0, 0]  # a job on many machines is counted once
    assert '<table class="machines many">' in big and ">GPU<" in big
    assert set(asked) == {"n[0-11]"} and len(asked) == 2 and len(read) == 1  # slurm is asked for a job and for a draw, never for each machine


def test_a_long_queue_keeps_every_job() -> None:
    long = "n" * 300
    page = queue_page(*(app.replace(queued(str(i), "alice"), name=f"p:normal:{long}-{i}") for i in range(200, 260)))
    assert 'Running <span class="meta">60</span>' in page and all(f">{long}-<wbr>{i}</a>" in page for i in (200, 259))
    assert numbers(page)["This machine"] == [60, 0]
    lined = queue_page(*(app.replace(queued(str(i), "alice"), state="PENDING", reason="Resources", node="") for i in range(200, 209)))
    assert "Show 6 more queued" in lined and "Show 3 more" not in lined and lined.count('data-key="job-') == 9


def test_filters_wait_behind_one_button_that_says_what_is_set() -> None:
    jobs = (queued("7", "alice"), app.replace(queued("8", "alice"), state="SUSPENDED"))
    button, chosen_button = (f'<details class="filters{css}" data-key="queue-filters"><summary>' for css in ("", " set"))
    plain = queue_page(*jobs)
    assert f"{button}Filters and search</summary>" in plain and ">Clear</a>" not in plain
    assert '<option value="Paused">Paused</option>' in plain and f'action="{MOUNT}/#h-queue"' in plain
    assert '<a class="skip" href="#h-queue">' in plain and '<a class="skip" href="#h-history">' in call(Fake(), "/history")[1] and f'<a class="skip" href="{MOUNT}/./#h-queue">' in call(Fake(), "/machines")[1]
    over = jobs_view.HistoryRow("30", "other:normal:old", "other", "bob", "cpu", "COMPLETED", "0:0", None, datetime(2026, 10, 19, 9), datetime(2026, 10, 19, 10), 60, 0, None)  # noqa: DTZ001
    page = queue_page(*jobs, query="?user=alice&q=train&sort=cores", history=lambda *_: [over])
    clear = f'<a class="meta clear" href="{MOUNT}/?sort=cores#h-queue">Clear</a>'
    assert f"{chosen_button}User: alice, Search: train</summary>" in page and f"</details>{clear}" in page  # beside the closed panel
    recent = page[page.index('id="h-recent"'):].split("</section>")[0]
    assert ">#30<" not in recent and "No finished job matches" in recent and clear in recent  # the search reaches the finished too
    chosen = queue_page(*jobs, query="?project=other", history=lambda *_: [over])
    assert ">#30<" in chosen and '<option value="other" selected>' in chosen  # a project only finished jobs have can be picked
    nothing = queue_page(*jobs, query="?q=nobody")
    assert f'No jobs match</strong>Clear a filter or the search. <a class="meta clear" href="{MOUNT}/#h-queue">' in nothing


def test_a_bar_has_three_parts_only_where_every_job_there_is_measured() -> None:
    have = {"cpus": 20, "cpus_used": 8, "mem_mb": 102400, "mem_used_mb": 51200}
    use = {"cores": 20.0, "cores_busy": 12.0, "mem_total": 120.0 * 1024**3, "mem_used": 90.0 * 1024**3}
    job = {"kind": app.Kind.RUNNING, "cores_now": 4.0, "mem_used": 30.0 * 1024**3, "mem_gpu": 10.0 * 1024**3}

    cores, memory = app._gauges(have, use, [job], lent=False, unified=True)
    assert (cores.held, cores.other, cores.busy) == (8.0, 8.0, 12.0) and memory.other == 50 * 1024**3  # 90 used, 40 by the job
    assert "8 of 20 cores held, 60% really busy (40% by others)" in app._gauge_cell(cores, "cores")  # one meaning, measured or not
    for jobs in ([job, job | {"cores_now": None, "mem_used": None}], None):  # one job unmeasured, or one paused
        cores, memory = app._gauges(have, use, jobs, lent=False, unified=False)
        assert (cores.other, cores.busy) == (None, 12.0) and (memory.other, memory.busy) == (None, 90.0 * 1024**3)
    cores, memory = app._gauges(have, use, [job], lent=True, unified=False)
    assert (cores.other, cores.busy, cores.total) == (None, None, 20.0) and memory.total == 102400 * 1024**2  # their use is their own
    # one card shared by three jobs is one block, partly held; a whole card held outside the queue is the others'
    assert app._cards_of(1, 1, 0, 3 * 3 / 12) == ((app.Card.JOBS, 0.75),)
    assert app._cards_of(3, 1, 1) == ((app.Card.JOBS, 1.0), (app.Card.OTHERS, 1.0), (app.Card.FREE, 0.0))


def test_every_job_is_one_row_of_the_same_columns_whatever_its_state_and_table() -> None:
    at = lambda hour, minute=0, day=19: datetime(2026, 10, day, hour, minute)  # noqa: DTZ001 - local, like the page's now
    epoch = lambda *a, **k: int(at(*a, **k).timestamp())
    running = app.replace(queued("7", "alice"), submitted=epoch(8, 20), start=epoch(9, 53), level=gpu_jobs.Level.HIGH)
    waiting = app.replace(queued("8", "alice"), state="PENDING", reason="Resources", node="", gpus=2, submitted=epoch(10, 10))
    paused = app.replace(queued("9", "alice"), state="PENDING", reason="JobHeldUser", node="", gpus=0, cpus=4, submitted=epoch(20, 46, day=18),
                         level=gpu_jobs.Level.LOW)
    suspended = app.replace(queued("10", "alice"), state="SUSPENDED", gpus=0, shards=1, submitted=epoch(8), start=epoch(9))

    def ended(job_id: str, state: str, code: str, gpus: int) -> jobs_view.HistoryRow:
        return jobs_view.HistoryRow(job_id, f"p:normal:run{job_id}", "p", "alice", "normal", state, code, at(8), at(9), at(9, 10), 600, gpus, 2 * 1024**3, cpus=4)

    record = {"what": "score /mnt/x/y.csv for the study", "log": "/logs/x.log", "command": ["python", "x.py"]}
    page = queue_page(running, waiting, paused, suspended, record=lambda *_a, **_k: record, elapsed=lambda: {"7": "1:00", "10": "5:00"},
                      history=lambda *_a: [ended("20", "COMPLETED", "0:0", 1), ended("21", "FAILED", "1:0", 0)])
    jobs, recent = page[page.index('id="h-queue"'):page.index('id="h-recent"')], page[page.index('id="h-recent"'):].split("</section>")[0]
    seen = {i: cells(row_of(jobs if i in {"7", "8", "9", "10"} else recent, i)) for i in ("7", "8", "9", "10", "20", "21")}
    badges = {"7": "Running", "8": "Queued", "9": "Paused", "10": "Paused", "20": "Completed", "21": "Failed"}
    for job_id, words in badges.items():
        assert seen[job_id]["state"].startswith(words), job_id
    assert [seen[i]["runs"] for i in badges] == ["GPU", "2 GPUs", "CPU", "part of a GPU", "GPU", "CPU"]
    assert (seen["7"]["num queued"], seen["7"]["num started"], seen["7"]["num took"]) == ("08:20", "09:53", "1 min 00 s")
    assert (seen["10"]["num queued"], seen["10"]["num started"], seen["10"]["num took"]) == ("08:00", "09:00", "5 min 00 s")
    assert (seen["8"]["num queued"], seen["8"]["num waited"]) == ("10:10", "queued 1 h 50 min")
    assert (seen["9"]["num queued"], seen["9"]["num waited"], seen["9"]["num res cores"]) == ("18 Oct 20:46", "queued 15 h 14 min", "4 asked")
    assert (seen["20"]["num started"], seen["20"]["num took"]) == ("09:10", "10 min 00 s") and seen["20"]["num queued"] == "09:00"
    assert seen["21"]["state"] == "Failedexit code 1" and seen["8"]["where"] == "gpu-node-1needs a free GPU" and seen["9"]["where"] == "gpu-node-1by hand"
    assert 'title="Today 09:53"' in row_of(jobs, "7")
    assert [seen[i]["level"] for i in badges] == ["High", "Normal", "Low", "Normal", "—", "—"]
    card = html.unescape(jobs[jobs.index('data-key="job-10"'):].split("</details>")[0])
    assert all(f"<dt>{label}</dt>" in card for label in ("Number", "User", "Runs on", "Machine", "Queued at", "Started", "Run for", "Cores", "Memory"))
    assert all(f"<dt class=\"long\">{label}</dt>" in card for label in ("Why", "Description", "Class")) and "Log, pause, cancel →" in card and "Log and details →" in recent and "<i>Paused</i>, makes way for higher work" in card
    told = "".join(re.findall(r"<table.*?</table>", without_hover(jobs + recent), flags=re.DOTALL))  # a row has no room for the description: its name says it on hover
    assert "study" not in told and "/mnt/" not in told and "/logs/" not in jobs + recent
    for table in (jobs, recent):  # the two are one table drawn twice: every row has a cell under every heading
        headings = len(re.findall(r"<th[ >]", table.split("</thead>")[0]))
        assert headings == len(app.QUEUE_COLUMNS)
        for row in re.findall(r'<tr class="job .*?</tr>', table, flags=re.DOTALL):
            assert row.count("<td") + row.count('colspan="2"') == headings, row
    assert "All history →" in recent and ">Ended<" in recent and ">Ended<" not in jobs and "Cores, average" in recent and "Memory, peak" in recent
    assert [part for part in re.findall(r'<tbody id="jobs-(\w+)">', jobs)] == ["running", "paused", "waiting"]
    both = [app.replace(waiting, job_id=i, submitted=epoch(hour)) for i, hour in (("11", 11), ("12", 6))]
    for order, ids in (("asc", ["7", "11", "12"]), ("desc", ["7", "12", "11"])):  # what runs first either way, then by the wait
        ran = queue_page(running, *both, query=f"?sort=running&order={order}", elapsed=lambda: {"7": "1:00"})
        assert re.findall(r'jobid">#(\d+)<', ran[ran.index('id="h-queue"'):ran.index('id="h-recent"')]) == ids, order
    back = queue_page(app.replace(waiting, reason=gpu_jobs.Reason.BEGIN_TIME))
    assert cells(row_of(back, "8"))["where"] == "gpu-node-1needs a free GPU" and "back in the queue; slurm offers it again" in row_of(back, "8") and "<dt class=\"long\">Why</dt><dd class=\"long\">needs a free GPU; back in the queue; slurm" in back  # one reason, then slurm's words
    behind = queue_page(app.replace(waiting, reason=gpu_jobs.Reason.PRIORITY))  # slurm's word for a job that is not the first in line
    assert cells(row_of(behind, "8"))["where"] == "gpu-node-1needs a free GPU" and "other jobs go first" in row_of(behind, "8")


def test_every_waiting_job_names_the_machine_in_whose_line_it_stands() -> None:
    node = site_config.load().nodes[0]
    gpu, lent = app.replace(node, name="big"), app.replace(node, name="small", gpus=(), part_time=True, address="x")
    site = app.replace(site_config.load(), nodes=(gpu, lent))
    job = app.replace(queued("8", "alice"), state="PENDING", node="")
    cpu = app.replace(job, gpus=0, partition=gpu_jobs.ANYWHERE_PARTITIONS)
    placed = {gpu_jobs.PLACED: {"folder": "/x"}}
    nowhere = app.NO_MACHINE_YET

    def stands(one: gpu_jobs.QueuedJob, record: dict[str, object], outside: str = "", viewer: str = "alice") -> tuple[str, str, str]:
        found = app._stand(one, record, outside, site, {"big": "Our big one", "colab": "Colab"}, viewer)
        return found.line, found.title, found.able

    assert stands(job, {}) == ("big", "Our big one", "") and stands(job, placed) == (nowhere, nowhere, "Our big one, or another")
    assert stands(app.replace(job, state="RUNNING"), placed)[0] == "big"  # it runs, and slurm has not named the machine yet
    assert stands(cpu, {}) == (nowhere, nowhere, "Our big one or small") and stands(app.replace(cpu, excluded="small"), {})[0] == "big"
    assert stands(app.replace(cpu, partition="cpu"), {})[0] == "big"  # a lent machine takes only what may go there
    assert stands(app.replace(cpu, partition="part_time"), {}) == ("small", "small", "")
    assert stands(app.replace(cpu, nowhere=True), placed)[:2] == (nowhere, nowhere) and stands(job, placed, "colab") == ("colab", "Colab", "")
    assert stands(job, {}, "colab", "bob")[0] == "colab of alice" and stands(job, {}, f"colab{app.borrowed.AT}bob", "bob")[0] == "colab"  # each user's own account, unless it is lent
    stuck = app._stand(app.replace(job, excluded="big"), placed, "", site, {}, "alice")
    assert stuck.line == nowhere and stuck.no_place


def test_a_paused_job_says_who_or_what_holds_it() -> None:
    held, kept = (app.replace(queued(i, "alice"), state="PENDING", reason="JobHeldUser", node="") for i in ("9", "10"))
    events = [gpu_jobs.Event("9", gpu_jobs.EventAction.PAUSE, "bob<", 1),
              gpu_jobs.Event("10", gpu_jobs.EventAction.GAVE_WAY, "root", 2, {"how": gpu_jobs.GaveWay.HELD, "message": "keeps room"})]
    page = queue_page(held, app.replace(kept, reason="JobHeldAdmin"), events=lambda _j: events)
    assert cells(row_of(page, "9"))["where"] == "gpu-node-1by bob<" and cells(row_of(page, "10"))["state"] == "Queued"
    later = [*events, gpu_jobs.Event("9", gpu_jobs.EventAction.RESUME, "bob<", 3)]
    assert cells(row_of(queue_page(held, events=lambda _j: later), "9"))["where"] == "gpu-node-1by hand"  # a pause since released is not this hold


def test_a_job_whose_run_goes_on_elsewhere_is_shown_as_running_while_it_holds_itself() -> None:
    backend = Fake().backend
    now = backend.now()
    began = now.timestamp() - 7200
    one = app.replace(queued("9", "alice"), state="PENDING", reason="job requeued in held state", node="", outside="colab", start=0)

    def look(actor: str = "alice", works: bool = True) -> list[gpu_jobs.Event]:
        return [gpu_jobs.Event("9", gpu_jobs.EventAction.PAUSE, actor, 5, {"until": app.pauses.PauseEnd(at=int(now.timestamp()) + 600, own=True).saved(),
                                                                            "run": {"since": began, "works": works, "stays": False}})]

    def row(events: list[gpu_jobs.Event], job: gpu_jobs.QueuedJob = one) -> dict[str, object]:
        return app._job_rows(app.replace(backend, queue=lambda: [job]), events)[0][0]

    shown = row(look())
    assert (shown["kind"], shown["started"], shown["elapsed_s"]) == (app.Kind.RUNNING, int(began), 7200)
    assert "its run works on that machine by itself since" in shown["waiting"] and "paused" not in shown["waiting"]
    assert row(look(), app.replace(one, reason="Resources"))["kind"] == app.Kind.RUNNING  # let go, and it waits for a core to look with
    assert row(look(works=False))["kind"] == app.Kind.WAITING
    assert row(look("mallory"))["kind"] == app.Kind.PAUSED  # everybody may write there
    by_hand = [*look(), gpu_jobs.Event("9", gpu_jobs.EventAction.PAUSE, "alice", 6, {})]
    assert row(by_hand)["kind"] == app.Kind.PAUSED
    assert row([*look(), gpu_jobs.Event("9", gpu_jobs.EventAction.PAUSE, "mallory", 6, {})])["kind"] == app.Kind.RUNNING
    until = app.pauses.PauseEnd(at=int(now.timestamp()) + 600, own=True)
    tries = lambda actor, end=until: [gpu_jobs.Event("9", gpu_jobs.EventAction.PAUSE, actor, 5, {"until": end.saved(), "reason": "none of T4 is free"})]
    waits = row(tries("alice"))  # it held itself until its next try, and nobody paused it
    assert (waits["kind"], waits["waiting"]) == (app.Kind.WAITING, f"tries again {until.text()}; none of T4 is free")
    assert row(tries("mallory"))["kind"] == row(tries("alice", app.replace(until, own=False)))["kind"] == app.Kind.PAUSED
    assert "Paused by" not in app._timeline_html(None, tries("alice"), now) and "none of T4 is free" in app._timeline_html(None, tries("alice"), now)
    let_go = [*look(), gpu_jobs.Event("9", gpu_jobs.EventAction.RELEASE, "root", 6, {})]
    assert row(let_go, app.replace(one, reason="Resources"))["kind"] == app.Kind.WAITING  # its run has ended
    buttons = app._buttons_html(one, False, runs=True)
    assert 'data-action="pause"' in buttons and 'data-action="resume"' not in buttons
    assert "Last looked at its run" in app._timeline_html(None, look(), now)


def test_only_the_last_few_finished_jobs_are_shown_newest_first() -> None:
    def ended(job_id: int, state: str, minute: int) -> jobs_view.HistoryRow:
        return jobs_view.HistoryRow(str(job_id), f"p:normal:run{job_id}", "p", "bob", "cpu", state, "0:0", None, datetime(2026, 10, 19, 9),  # noqa: DTZ001
                                    datetime(2026, 10, 19, 10, minute), 3600, 0, None)  # noqa: DTZ001

    finished = [ended(99, "FAILED", 0), *(ended(20 + i, "COMPLETED", 1 + i) for i in range(app.RECENT_ROWS + 1))]
    page = queue_page(history=lambda *_: finished)
    recent = page[page.index('id="h-recent"'):].split("</section>")[0]
    newest = 20 + app.RECENT_ROWS
    assert recent.count('<tr class="job ') == app.RECENT_ROWS and recent.index(f">run{newest}</a>") < recent.index(f">run{newest - 1}</a>")
    assert ">run99</a>" not in recent  # failed or not, the oldest goes
    assert page.count(f"{len(finished)} in 24 hours, 1 failed") == 2 and recent.count('data-key="over-') == app.RECENT_ON_A_PHONE  # both layouts tell of all


@pytest.mark.parametrize(("code", "words"), [("0:0", ""), ("5:0", "exit code 5"), ("0:9", "ended by signal 9"), ("0:125", "")])
def test_how_a_job_ended_in_words(code: str, words: str) -> None:
    assert app._exit_words(code) == words  # 125 is slurm's mark for out of memory, which the state says already


def test_history_says_how_many_ended_how_and_why_and_every_sum_agrees() -> None:
    at = lambda day, h: datetime(2026, 10, day, h)  # noqa: DTZ001, E731 - local, like the times sacct prints; the page's now is the 19th, 12:00

    def job(number: int, name: str, state: str, end: datetime | None, code: str = "0:0") -> jobs_view.HistoryRow:
        began = state != "CANCELLED"
        return jobs_view.HistoryRow(str(number), name, name.split(":")[0], "ann", "normal", state, code, at(17, 0), at(17, 1) if began else None, end, 60, 1, None, node="box" if began else "")

    logs = {"a": "Traceback (most recent call last):\n  x\nFileNotFoundError: [Errno 2] No such file or directory: 'data/today.csv'", "b": "loading\nstep 5 <i>"}
    here = [job(1, "p:resume:a", "FAILED", at(19, 8), "1:0"), job(2, "q:resume:a", "FAILED", at(19, 9), "1:0"), job(3, "p:resume:b", "FAILED", at(19, 9), "3:0"),
            job(4, "p:resume:a", "COMPLETED", at(19, 10)), job(5, "p:resume:c", "CANCELLED", at(19, 10)), job(6, "p:resume:d", "RUNNING", None),
            job(7, "p:resume:e", "FAILED", at(19, 11)), job(8, "p:resume:old", "TIMEOUT", at(18, 11)), job(9, "p:resume:old", "COMPLETED", at(18, 10)),
            job(10, "q:resume:a", "COMPLETED", at(18, 13))]  # before it failed
    there = app.sites_view.Job("70", "p:resume:far", "FAILED", started=at(19, 7).timestamp(), ended=at(19, 8).timestamp())
    waited = dataclasses.replace(there, job="72", state="CANCELLED", started=0.0)  # cancelled in the line there: it never began, wherever it stood
    lost = dataclasses.replace(there, job="71", state=app.sites_view.GONE, submitted=at(19, 7).timestamp(), started=0.0, ended=0.0)
    since = {"": at(1, 0), "far": at(1, 0)}
    view = app.pool_view
    pool = view.Pool((view.Machine("box", view.Terms("Our DGX", "everyone"), view.State.BUSY, "x"), view.Machine("idle", view.Terms("Idle (at night)", "everyone"), view.State.FREE, "x"),
                      view.Machine("far", view.Terms("Far", "ann"), view.State.BUSY, "x", host="f")), (view.Account("lent", "colab", view.Terms("Colab", "everyone"), (), 1, 0),))
    called = {m.name: SimpleNamespace(name=m.name, access=m.terms) for m in (*pool.machines, *pool.accounts)}
    fake = Fake("ann")
    backend = app.replace(fake.backend, queue=lambda: [queued("7", "ann")], history=lambda *_a: here, other_sites=lambda: [app.OtherSite("far", (), (there, waited, lost))],
                          pool=lambda: pool, pool_site=lambda: SimpleNamespace(nodes=(), remotes=called, outside={}),
                          record=lambda job_id, **_k: {"log": "a" if job_id in {"1", "2"} else "b", "legs": [{"outside": "lent"}] if job_id == "3" else []}, log_tail=lambda path, **_k: logs[path],
                          recorded=lambda name: since[name].timestamp())
    page = app.history_page(backend, {})

    def lines(page: str) -> dict[str, tuple[str, ...]]:
        """The machines' table: each line's three numbers and, where it tells them, its share and its reason."""
        table = page[page.index('<table class="machines ended">'):].split("</table>")[0]
        rows = [[re.sub(r"<[^>]+>", "", cell).strip() for cell in re.findall(r"<td.*?</td>", row, flags=re.DOTALL)] for row in table.split("<tr")[1:]]
        return {row[0]: tuple(row[1:]) for row in rows if len(row) > 1}

    assert "<h1>9 jobs ended in 24 hours</h1>" in page  # not what runs, nor what is back in the line
    told = lines(page)
    # the job that Colab ran counts there, though this slurm names its own machine; the one that began nowhere has a line of its own
    assert told == {"All machines1 more did not say how": ("4", "2", "2", "44% of 9 failed", "File not found: data/today.csv 2 of 42 other reasons"),
                    "Never startedhad no machine": ("0", "0", "2", "", ""), "Our DGX": ("2", "2", "0", "50% of 4", "File not found: data/today.csv 2 of 2"),
                    "Far1 more did not say how": ("1", "0", "0", "50% of 2", "Reason not known: its log is on Far 1 of 1"),
                    "Colab": ("1", "0", "0", "100% of 1", "Reason not known: no error in its log 1 of 1")}
    assert "No job ended: Idle" in page and page.index("Our machines") < page.index("Other slurm clusters") < page.index("Services and other computers")
    board = [tuple(re.findall(r'class="n[^"]*"[^>]*>([\d,]+)<', row)[:3]) for row in page.split('class="brow ')[2:]]  # below its headings
    assert board[0] == ("4", "2", "2") and sorted(board) == sorted(row[:3] for row in told.values())  # a phone's numbers are the table's
    phone = page[page.index('aria-label="How the jobs'):]
    assert page.count("The 24 hours before: 50% failed (1), 1 completed, 0 cancelled") == 2 and ">0 asked<" not in page
    assert '<a class="n" href="history?result=failed&amp;machine=Our+DGX#h-history">2<' in phone  # a number to its jobs, as on the wide table
    parts = page[page.index('id="h-history"'):].split('<tr class="part">')[1:]
    assert [(re.sub(r"<[^>]+>", "", part.split("</th>")[0]), part.split("</table>")[0].count('<tr class="job ')) for part in parts] == [
        ("Our DGX 2 failed · 2 completed", 4), ("Far 1 failed · 1 more did not say how", 2), ("Colab 1 failed", 1), ("Never started 2 cancelled", 2)]
    only_far = app.history_page(backend, {"project": ["p"], "q": ["far"]})
    assert 'href="#e-Our-DGX"' in page and 'href="#e-Our-DGX"' not in only_far and 'href="history?machine=Our+DGX#h-history"' in only_far  # no section below: the way to its list
    recent = app.index_page(backend, "", {"machine": ["Colab"]}).split('id="h-recent"')[1]
    assert re.findall(r'jobid">#(\d+)', recent) == ["3"]  # the Queue page too finds it at the machine that ran it
    assert page.count('id="e-Our-DGX"') == 1 and 'data-k="machine"' not in page
    causes = [re.sub(r"<[^>]+>", "", text) for text in re.findall(r'<details class="cause[^"]*" .*?<summary>(.*?)</summary>', page)]
    kept_failing = page[page.index('data-key="not-since"'):page.index('data-key="cause-')]
    assert causes[0] == "Not completed sincemay still need you3" and re.findall(r'jobid">#(\d+)', kept_failing.split("</table>")[0]) == ["2", "3", "70"]
    assert causes[1:] == ["File not found: data/today.csv2 projects · 1 of 2 later completed2", "Reason not known: no error in its logp · none completed since1", "Reason not known: its log is on Farp · none completed since1"]
    assert '<span class="meta">1 of 4 later completed</span>' in page and parts[0].count("later completed, 10:00") == 1  # and in its own row
    assert '<p class="most">Most in <b>p</b>, 3 of 4</p>' in page and "step 5 &lt;i&gt;" in page and 'later completed, 10:00 <a href="job/4">#4</a>' in page  # the last line of a log without an error
    one_file = app.replace(backend, failures={}, log_tail=lambda *_a, **_k: "[job] 2 leg 0: x\nValueError: of job 2")
    assert "Reason not known: its log was overwritten" in app.history_page(one_file, {}) and app._log_text(one_file, "3", "b", "ann") == f"{app.OVERWRITTEN} 2"
    assert app._why_failed("[job] x\nTraceback (most recent call last):") == "" and app.history_page(backend, {"after": ["junk"]})  # a cut log; an address of somebody's own
    assert app._why_failed("Traceback (most recent call last):\n  x\nImportError: Error loading 'a.B':\nModuleNotFoundError(\"No module named 'a'\")\nAre you sure?") == "ImportError: Error loading 'a.B': ModuleNotFoundError(\"No module named 'a'\")"
    for log, why in (("ValueError: old\n[job] 70 leg 0: x\nValueError: bad width\n[job] 71 leg 0: y\nKeyError: 1", "Bad width"), (jobs_view.NO_LOG, "Reason not known: no log found on Far")):
        brought = app.history_page(app.replace(backend, failures={}, log_there=lambda name, job, log=log: log if (name, job.job) == ("far", "70") else None), {})
        assert lines(brought)["Far1 more did not say how"][-1] == f"{why} 1 of 1" and ("bad width" in brought) == (why == "Bad width")
    since["far"] = at(18, 11)  # recorded only for half of the time before: no comparison
    assert "hours before" not in app.history_page(backend, {})
    week = app.history_page(backend, {"since": ["2026-10-13"]})
    days = [re.findall(r">([^<>]+)</(?:a|td)>", row) for row in week.split('<table class="by-day">')[1].split("</table>")[0].split("<tr>")[2:]]
    assert days == [["Mon 19 Oct", "4", "1", "2"], ["Sun 18 Oct", "1", "2", "0"]] and "11 jobs ended" in week  # each day says its own
    ours = app.history_page(backend, {"since": ["2026-10-13"], "machine": ["Our DGX"]})
    assert "Our DGX: 6 of 11" in ours and ours.count("2 failed · 1 completed<") == ours.count("1 failed · 2 completed<") == 2  # one machine: its days, on both sizes
    failed = app.history_page(backend, {"result": ["failed"], "cause": ["File not found: data/today.csv"]})
    assert "Failed, File not found: data/today.csv: 2 of 9" in failed and failed.split('id="h-history"')[1].count('<tr class="job ') == 2
    later = app.history_page(backend, {"since": ["2027-02-01"], "until": ["2027-02-03"]})
    assert "have not come yet" in later and "0 jobs" not in later
    nothing, silent = (app.history_page(app.replace(fake.backend, history=lambda *_a, answer=answer: answer), {}) for answer in ([], None))
    assert "0 jobs ended" in nothing and "No job ended in these 24 hours" in nothing and 'id="h-why"' not in nothing
    assert app.NO_RECORDS in silent and "0 jobs" not in silent and app.NO_RECORDS in queue_page(history=lambda *_a: None)


def test_a_job_had_the_whole_gpu_of_a_service_and_a_part_only_where_gpus_are_shared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    site = SimpleNamespace(remotes={"far": None}, outside={"colab": None})
    assert [app._parts_there(4, outside, site) for outside in ("", "far", "colab", "another's")] == [4, 4, 0, 0]
    monkeypatch.setattr(app.book, "path_of", lambda site: tmp_path / f"{site}.jsonl")
    for at, kind, job in ((1.0, "T4", "7"), (2.0, "L4", "7"), (3.0, "A100", "8")):
        app.book.write(tmp_path / "colab.jsonl", app.book.Entry(f"m{at}", "w", job, "p", kind, at, at))
    record = {gpu_jobs.OUTSIDE: {"site": "colab", "accelerators": ["T4", "L4", "A100"]}}
    assert [app._had_there(record, "colab", job) for job in ("7", "9")] == ["L4", ""]  # the last it had, never all it could have had
    assert app._had_there({gpu_jobs.OUTSIDE: {"accelerators": ["M2"]}}, "mac", "9") == "M2"


def test_among_reasons_as_frequent_one_that_names_a_cause_comes_first() -> None:
    rows = [{"why": why} for why in (app.endings.NO_LOG, app.endings.OWN_CHECK, "Ran out of memory", app.endings.NO_ERROR, app.endings.NO_ERROR)]
    assert [cause for cause, _rows in app._by_cause(rows)] == [app.endings.NO_ERROR, "Ran out of memory", app.endings.NO_LOG, app.endings.OWN_CHECK]


def test_history_draws_the_newest_of_each_machine_and_leads_to_the_rest() -> None:
    noon = datetime(2026, 10, 19, 12)  # noqa: DTZ001
    rows = [jobs_view.HistoryRow(str(n), "p:resume:a", "p", "ann", "normal", "COMPLETED", "0:0", noon, noon, noon - timedelta(minutes=n), n, 1, None, node="one" if n % 2 else "two")
            for n in range(1, 131)]
    backend = app.replace(Fake().backend, queue=list, history=lambda *_a: rows)
    page = app.history_page(backend, {})
    assert page.count('<tr class="job ') == 2 * app.OF_A_MACHINE and page.count('<details class="jcard') == 2 * app.OF_A_MACHINE_ON_A_PHONE and page.count("All 65 jobs →") == 4 and 'class="pager"' not in page
    href = html.unescape(re.search(r'href="(history\?machine=one#[^"]+)">All 65', page)[1])
    one = app.history_page(backend, parse_qs(href.partition("?")[2].partition("#")[0]))
    assert one.count('<tr class="job ') == app.HISTORY_PAGE and "of 65 jobs" in one and "one: 65 of 130" in one
    midnight = app.replace(backend, history=lambda *_a: [dataclasses.replace(rows[0], end=datetime(2026, 10, 18))])  # noqa: DTZ001
    assert [re.search(r"<h1>(\d+)", app.history_page(midnight, {"since": [day], "until": [day]}))[1] for day in ("2026-10-17", "2026-10-18")] == ["0", "1"]  # on one day, not on both
    longest = app.history_page(backend, {"sort": ["took"], "order": ["desc"]})
    assert re.findall(r'jobid">#(\d+)', longest)[:2] == ["129", "127"] and "newest first" not in longest  # sorted within each machine


def test_use_compares_only_what_was_recorded_and_its_parts_make_the_whole() -> None:
    now = datetime(2026, 10, 19, 12, 0)  # noqa: DTZ001 - local; seven days: from Tuesday the 13th
    site = site_config.parse({"name": "t", "nodes": [{"name": "own", "cpus": 8, "real_memory_mb": 60000, "gpus": [{"type": "g", "device": "/dev/nvidia0", "index": 0, "uuid": "u"}]}], "remote": {"far": {"host": "f", "submit_command": "s", "root": "/r"}}})
    at = lambda day, h: datetime(2026, 10, day, h).timestamp()  # noqa: DTZ001, E731

    def use(machine: str, project: str, day: int, hours: float) -> object:
        return app.usage.Use("ann", project, machine, "g", hours, 4 * hours, ended_core_hours=4 * hours if machine == "own" else 0.0,
                             spent_core_hours=hours if machine == "own" else 0.0, start=at(day, 0), end=at(day, 0) + 3600 * hours)

    this_week = [use("own", "p", 13, 24), use("own", "p", 14, 24), use("own", "q", 15, 6), use("own", "q", 16, 24), use("own", "p", 17, 24), use("own", "p", 18, 24), use("own", "p", 19, 2),
                 use("far", "q", 18, 20), *(use("own", f"small{n}", 15, 0.5) for n in range(12))]
    before = [use("own", "p", 9, 12)]
    since = {"": at(1, 0), "far": at(16, 0)}
    fake = Fake()
    backend = app.replace(fake.backend, site=lambda: site, pool_site=lambda: site, now=lambda: now, recorded=lambda name: since[name],
                          used=lambda *_a: before + this_week)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(app, "_today", now.date)
        page = app.projects_page(backend, {})
        month = app.projects_page(backend, {"since": ["2026-09-20"]})
        silent = app.projects_page(app.replace(backend, used=lambda *_a: [], recorded=lambda _name: None), {})
    plain = html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<svg.*?</svg>", "", page, flags=re.DOTALL)))
    said = " ".join(plain.split())
    assert "own 82% of the time its GPU had a job up from 8% in the same time before" in said and "Most idle: Thu 15 Oct , no job for 18.0 of 24 h" in said  # 128 of 156 hours: jobs that share the GPU cover their hours once; today is emptier, and not over
    assert "Top project p 98.0 GPU-hours Top machine" in said  # no figure of a week in which one machine was not recorded
    assert "own 134.0 GPU-hours 12.0 in the same time before All together 2 machines 1 of them recorded only since 16 Oct 154.0 GPU-hours Projects" in said and "far since 16 Oct 20.0 80" in said
    assert "4 more, 2.0 GPU-hours together" in said and "134 of 536" in said
    lists = [re.findall(r'<td class="num r">([\d.,]+)</td><td class="num r">([\d,]+)</td>', part) for part in re.split(r'id="h-(?:projects|machines|people|chart)"', page)[1:4]]
    assert [round(sum(float(gpu) for gpu, _ in rows), 1) for rows in lists] == [154.0] * 3 and [sum(int(core) for _, core in rows) for rows in lists] == [616] * 3
    since["far"] = at(1, 0)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(app, "_today", now.date)
        assert "154.0</b> GPU-hours<small>12.0 in the same time before" in app.projects_page(backend, {})
    assert "since=2026-10-15&amp;until=2026-10-15" in page and app._window({"since": ["2026-10-18"], "until": ["2026-10-02"]}) == ("2026-10-02", "2026-10-18")
    assert "had a job since 1 Oct" in month and "0% in" not in month  # what was not recorded is not idle time
    assert f"own: {app.NO_RECORDS.lower()}" in silent and "0%" not in silent and "No job had" not in silent and "Load the page again" in silent


#: What each page tells, by the words that head it. A new design may move these; one that drops any needs the owner's yes, and then
#: the line goes from here in the same commit (25 December 2026: a redesign lost the user of every job, and nobody noticed or said so).
HEADINGS = {
    "/": ["State", "Job", "Priority", "Project", "User", "Runs on", "Running", "Queued", "Queued at", "Started", "Run for", "Cores used", "Memory used",
          "Ended", "Cores, average", "Memory, peak", "Machine", "GPU", "Cores", "Memory", "What runs there"],
    "/history": ["Failed", "Completed", "Cancelled", "Share failed", "Most frequent reason", "Machines", "Jobs", "Job", "Project", "Result", "Queued at", "Started", "Ended", "Run for", "Runs on", "Machine", "Memory, peak", "Cores, average", "User"],
    "/projects": ["Projects", "Machines", "People", "Project", "Machine", "Person", "GPU-hours", "core-hours", "GPU-hours by project", "Core-hours by project", "Sun 18 Oct 2026", "used",
                  "All machines", "gpu-node-1: core-hours given to jobs", "Of what ended jobs were given, they used"],
    "/machines": ["Full", "Opens when a job asks", "Now", "GPU", "Cores free", "Memory free", "Who may use it", "Where", "Cost", "Credit lasts",
                  "Credit left", "Credit renews", "Machines open now", "Used in the last 0 days"],
    "/specifications": ["GPU", "Processor", "Memory", "Timed"],
}
JOB_PAGE = ("Description", "Class", "User", "Priority", "Partition", "GPUs", "Memory asked", "Project", "Timeline", "Dependencies", "Log")


def test_no_page_loses_anything_it_told(monkeypatch: pytest.MonkeyPatch) -> None:
    fake, view = Fake("alice"), app.pool_view
    terms = view.Terms("Far", "alice", ends=date(2027, 1, 11))
    node = {"name": "gpu-node-1", "here": 1, "comment": "available_mb=90000;total_mb=120000;cores=20;cores_busy=9.8;gpu_procs=1;gpu_leases=0;gpu_watts=77",
            "cpus": 20, "cpus_used": 13, "mem_mb": 83000, "mem_used_mb": 37200, "gpus": 1, "gpus_used": 1, "shards": 0, "shards_used": 0}
    pool = view.Pool((view.Machine("gpu-node-1", view.Terms("Our DGX", "everyone"), view.State.BUSY, "GPU in use", gpus=1, gpu="GB10", cores=20, memory_gb=87.0),
                      view.Machine("far", terms, view.State.BUSY, "x", host="f", gpus=1, gpu="A100", cores=96, memory_gb=257.0, waiting=3, ours_waiting=1)),
                     (view.Account("lent", "colab", view.Terms("Colab", "everyone"), (view.Offer("T4", "cuda", 16, 2, 13, 2.0, True),), 2, 0, credit=view.Credit(110.0, "units", 0)),))
    over = jobs_view.HistoryRow("20", "p:resume:run", "p", "bob", "normal", "COMPLETED", "0:0", datetime(2026, 10, 19, 8), datetime(2026, 10, 19, 9),  # noqa: DTZ001
                                datetime(2026, 10, 19, 10), 3600, 1, 2 * 1024**3, cpus=4)  # noqa: DTZ001
    live = {"cpu": 2 * 10**9, "mem_avg": 10**9, "mem_peak": 3 * 10**9, "cores_now_milli": 500, "cores_peak_milli": 1500, "cpu_ms": 60_000}
    fake.application = app.make_application(app.replace(fake.backend, pool=lambda: pool, node_capacity=lambda: [node], history=lambda *_a: [over], live_memory=lambda _j: live,
                                                        queue=lambda: [app.replace(queued("7", "alice"), cpus=4), queued("8", "bob")],
                                                        record=lambda *_a, **_k: {"what": "a study", "job_class": "restart"}))
    pages = {path: call(fake, path)[1] for path in (*HEADINGS, "/job/7")}
    site = site_config.parse({"name": "t", "nodes": [{"name": "gpu-node-1", "cpus": 20, "real_memory_mb": 60000, "gpus": [{"type": "g", "device": "/dev/nvidia0", "index": 0, "uuid": "u"}]}]})
    start = datetime(2026, 10, 18).timestamp()  # noqa: DTZ001
    pages["/projects"] = app.projects_page(app.replace(fake.backend, site=lambda: site, recorded=lambda _name: 1.0, used=lambda *_a: [
        app.usage.Use("bob", "p", "gpu-node-1", "g", 1.0, 4.0, ended_core_hours=4.0, spent_core_hours=1.0, start=start, end=start + 3600)]), {"since": ["2026-10-13"]})
    for path, headings in HEADINGS.items():
        there = {re.sub(r"<[^>]+>", "", text).strip() for text in re.findall(r"<(?:th|h2|h3|dt)\b[^>]*>(.*?)</(?:th|h2|h3|dt)>", pages[path], flags=re.DOTALL)}
        assert not (gone := [h for h in headings if h not in there]), f"{path} no longer tells: {gone}; it has {sorted(there)}"
    assert not [word for word in JOB_PAGE if f">{word}<" not in pages["/job/7"]]
    queue, (mine, ended) = pages["/"], (row_of(pages["/"], i) for i in ("7", "20"))
    assert (cells(mine)["user"], cells(row_of(queue, "8"))["user"], cells(ended)["user"]) == ("alice", "bob", "bob")
    assert 'title="a study\nClass restart: Never pre-empted' in mine and cells(mine)["level"] == "Normal" and "a study" in ended
    assert 'title="average 1.0, peak 1.5"' in mine and 'title="average 1.0 GB, peak 3.0 GB"' in mine
    assert "GB10, 77 W" in queue and "2 jobs of others wait, goes away 11&nbsp;Jan&nbsp;2027" in queue
