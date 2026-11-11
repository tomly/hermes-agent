"""Cowork-inspired bounded automatic re-runs for cron fires that never reached the model.

Contract (cron/unreachable_retry.py): a recurring job whose run fails with a transient
network/DNS error before ANY model call gets its ``next_run_at`` pulled earlier along a
bounded ladder (5/15/30 min); a run that reaches the model resets the ladder, and the
ladder never fires past its last rung.
"""

from datetime import datetime, timedelta, timezone, UTC
from types import SimpleNamespace

import openai
import pytest

import cron.scheduler as sched
from cron import unreachable_retry as ur
from cron.scheduler_bookkeeping import finish_completed_run
from cron.jobs import create_job, get_due_jobs, get_job, load_jobs, mark_job_run, save_jobs


@pytest.fixture
def tmp_cron_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _iso(dt: datetime) -> str:
    return dt.isoformat()


def test_unreachable_failure_pulls_next_run_earlier_then_ladder_exhausts(
    tmp_cron_home, monkeypatch,
):
    """Failed-unreachable runs re-fire on the 5/15/30-minute ladder instead of waiting a
    full period, and the ladder stops after its last rung (falls back to the schedule). A
    cron job's ladder instant is off its lattice yet must be due, not re-anchored as a stale
    expression edit."""
    # Interval, not a cron expression: the natural next fire is always a full day out. A
    # fixed clock time ("0 3 * * *") makes the 30-minute rung land past the natural fire
    # in the half hour before it, and plan_retry rightly yields to the schedule (CI red).
    job = create_job("nightly report", "every 24h")
    job_id = job["id"]

    now = datetime.now(UTC)
    for i, delay in enumerate(ur.RETRY_DELAYS_SECONDS):
        assert mark_job_run(job_id, False, "ConnectError: dns", model_unreachable=True)
        j = get_job(job_id)
        nxt = datetime.fromisoformat(j["next_run_at"])
        # Pulled to roughly now + ladder delay, far before the daily occurrence.
        assert timedelta(0) < nxt - now <= timedelta(seconds=delay + 120), (
            f"attempt {i}: expected retry ~{delay}s out, got {nxt - now}")
        assert j[ur.STATE_KEY]["attempt"] == i + 1

    # Ladder exhausted: the next unreachable failure keeps the natural schedule.
    assert mark_job_run(job_id, False, "ConnectError: dns", model_unreachable=True)
    j = get_job(job_id)
    assert j.get(ur.STATE_KEY) is None
    assert datetime.fromisoformat(j["next_run_at"]) - now > timedelta(hours=1)

    pinned = datetime(2026, 9, 18, 12, 1, tzinfo=UTC)
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: pinned)
    monkeypatch.setattr(ur, "_hermes_now", lambda: pinned)
    weekly = create_job("weekly digest", "0 12 * * 5")
    assert mark_job_run(weekly["id"], False, "ConnectError: dns", model_unreachable=True)
    retry_at = datetime.fromisoformat(get_job(weekly["id"])["next_run_at"])
    assert retry_at == pinned + timedelta(seconds=ur.RETRY_DELAYS_SECONDS[0])
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: retry_at + timedelta(seconds=1))
    assert weekly["id"] in {due["id"] for due in get_due_jobs()}

    # A direct jobs.json expression edit while a retry is parked re-anchors without firing.
    assert mark_job_run(weekly["id"], False, "ConnectError: dns", model_unreachable=True)
    retry_at = datetime.fromisoformat(get_job(weekly["id"])["next_run_at"])
    jobs = load_jobs()
    next(j for j in jobs if j["id"] == weekly["id"])["schedule"]["expr"] = "0 9 * * 1"
    save_jobs(jobs)
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: retry_at + timedelta(seconds=1))
    assert weekly["id"] not in {due["id"] for due in get_due_jobs()}


def test_flattened_connection_error_is_unreachable_and_parks_ladder(tmp_cron_home):
    """2026-10-20 arxiv-agent-daily gap: a model-gateway blip surfaces to the scheduler as a
    bare ``RuntimeError("Connection error.")`` — the turn terminal path flattens the OpenAI
    SDK's ``APIConnectionError`` to its message text (cron.scheduler
    ``_final_response_from_result``). That shape classified as NOT transient, so no re-run
    ladder was parked and the daily report was lost for the day. Locks: the flattened text,
    the typed SDK exception and a chained cause are all unreachable failures at zero API
    calls; any API spend is not; lookalike business text is not; and the classified failure
    parks the 300/900/1800s ladder."""
    zero_spend = SimpleNamespace(session_api_calls=0)
    spent = SimpleNamespace(session_api_calls=3)

    typed = openai.APIConnectionError(request=None)
    flattened = RuntimeError("Connection error.")
    chained = RuntimeError("Connection error.")
    chained.__cause__ = openai.APIConnectionError(request=None)
    for exc in (typed, flattened, chained):
        assert ur.is_model_unreachable_failure(exc, zero_spend) is True, type(exc).__name__
        assert ur.is_model_unreachable_failure(exc, spent) is False, "API calls were made"
        assert ur.is_model_unreachable_failure(exc) is True
    # The exact-match rule must not sweep errors that merely mention the phrase.
    assert ur.is_model_unreachable_failure(
        RuntimeError("upstream rejected the request: Connection error header missing")) is False

    # The classified failure drives the real bookkeeping ladder (5/15/30 min).
    job_id = create_job("arxiv daily", "every 24h")["id"]
    now = datetime.now(UTC)
    for i, delay in enumerate(ur.RETRY_DELAYS_SECONDS):
        assert ur.is_model_unreachable_failure(flattened, zero_spend)
        assert mark_job_run(job_id, False, "RuntimeError: Connection error.",
                            model_unreachable=True)
        j = get_job(job_id)
        nxt = datetime.fromisoformat(j["next_run_at"])
        assert timedelta(0) < nxt - now <= timedelta(seconds=delay + 120), (
            f"attempt {i}: expected retry ~{delay}s out, got {nxt - now}")
        assert j[ur.STATE_KEY]["attempt"] == i + 1


def test_final_response_raise_chains_the_typed_api_error():
    """The cron flatten point must keep the turn's typed exception reachable as ``__cause__``:
    the unreachable-model classifier walks the cause chain, so a bare RuntimeError with only
    the message text (this file's 2026-10-20 defect) reads as a permanent failure."""
    from cron.scheduler import _final_response_from_result

    cause = RuntimeError("sentinel: original typed error")
    agent = SimpleNamespace(_terminal_api_error=cause)
    with pytest.raises(RuntimeError) as exc_info:
        _final_response_from_result(
            {"failed": True, "error": "Connection error."}, "job", "job", object, agent=agent)
    assert exc_info.value.__cause__ is cause

    # No stamped exception (older agents, non-turn failures): plain raise, no suppression.
    with pytest.raises(RuntimeError) as plain:
        _final_response_from_result({"failed": True, "error": "boom"}, "job", "job", object)
    assert plain.value.__cause__ is None and plain.value.__suppress_context__ is False


def test_will_retry_mirrors_plan_retry_yield(tmp_cron_home):
    """``will_retry`` answers True only when ``plan_retry`` would park a re-run. Called after
    ``mark_job_run`` — valid, the predictor reads only persisted job state."""
    fast = create_job("fast poll", "every 2m")
    assert mark_job_run(fast["id"], False, "ConnectError: dns", model_unreachable=True)
    j = get_job(fast["id"])
    assert j is not None
    assert j.get(ur.STATE_KEY) is None, "2m cadence beats the 5m rung: plan_retry yields"
    assert ur.will_retry(j) is False, "yielded: no re-run is scheduled, notice must go out"

    slow = create_job("nightly report", "every 24h")
    assert mark_job_run(slow["id"], False, "ConnectError: dns", model_unreachable=True)
    js = get_job(slow["id"])
    assert js is not None
    assert js[ur.STATE_KEY]["attempt"] == 1
    assert ur.will_retry(js) is True, "5m rung beats the 24h cadence: re-run is scheduled"

    mid = create_job("ten minute sync", "every 10m")
    assert mark_job_run(mid["id"], False, "ConnectError: dns", model_unreachable=True)
    jm = get_job(mid["id"])
    assert jm is not None
    # 10m cadence beats the 15m and 30m rungs: the ladder can never climb past attempt 1,
    # so the exhaustion escape is unreachable. At attempt 1 the next (15m) rung loses to the
    # 10m run, so this failure's notice goes out rather than being held for a retry.
    assert jm[ur.STATE_KEY]["attempt"] == 1
    assert ur.will_retry(jm) is False, "10m cadence beats the 15m rung: yielded, notice goes out"

    last = create_job("final run", "every 24h", repeat=1)
    assert ur.will_retry(get_job(last["id"])) is False, "final finite repeat completes the job"


def test_reaching_the_model_resets_ladder_and_oneshots_never_retry(tmp_cron_home):
    """Any run that reached the model clears retry state; one-shots (pre-claimed
    dispatch, at-most-times #38758) never enter the ladder."""
    job = create_job("hourly sync", "every 12h")
    job_id = job["id"]
    assert mark_job_run(job_id, False, "ConnectError: dns", model_unreachable=True)
    assert get_job(job_id)[ur.STATE_KEY]["attempt"] == 1

    # A normal failed run (model reached) resets the ladder and stays on schedule.
    assert mark_job_run(job_id, False, "agent error")
    j = get_job(job_id)
    assert j.get(ur.STATE_KEY) is None
    now = datetime.now(UTC)
    assert datetime.fromisoformat(j["next_run_at"]) - now > timedelta(hours=11)

    # One-shot: flag is ignored, no retry state, no resurrection.
    once = create_job("one shot", _iso(datetime.now(UTC) + timedelta(minutes=1)))
    assert mark_job_run(once["id"], False, "ConnectError: dns", model_unreachable=True)
    remaining = get_job(once["id"])
    assert remaining is None or remaining.get(ur.STATE_KEY) is None


@pytest.mark.parametrize("rung_tail", ["finish", "crash", "worker", "ownership_lost"])
def test_ladder_reruns_do_not_spend_extra_repeat_budget(tmp_cron_home, monkeypatch, rung_tail):
    """A ladder re-run repeats an occurrence that already counted toward ``repeat``, so it must
    not count again. Otherwise an outage that outlasts the ladder retires a finite job with zero
    model calls, where the same outage with the ladder off costs it one run (#109990 fixed only
    the final-run notice). Drives the tick's claim hand-off and bookkeeping tail: the claimed
    snapshot's ``next_run_at`` has already moved to the natural slot when the run is recorded."""
    clock = [datetime.now(UTC)]
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: clock[0])
    monkeypatch.setattr(ur, "_hermes_now", lambda: clock[0])
    monkeypatch.setattr(sched, "finish_execution", lambda *_a, **_kw: None)
    runs = []
    monkeypatch.setattr(sched, "run_one_job", lambda job, **_kw: runs.append(job) or True)
    # "crash": a rung whose run raises leaves through the crash tail, which must not count it either.
    monkeypatch.setattr(sched, "run_job", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(sched, "mark_execution_running", lambda *_a, **_kw: {})
    monkeypatch.setattr(sched, "_deliver_crash_failure", lambda *_a, **_kw: (None, "suppressed"))
    job_id = create_job("digest", "every 24h", repeat=2)["id"]

    held = []
    # Every fire (the occurrence and each rung) carries its own execution id, as in production:
    # completions are deduplicated per execution, so a reused id would make later rungs no-ops.
    for rung in range(1 + len(ur.RETRY_DELAYS_SECONDS)):  # the occurrence, then every rung
        execution_id = f"exec-{rung}"
        clock[0] = datetime.fromisoformat(get_job(job_id)["next_run_at"]) + timedelta(seconds=1)
        due = next(d for d in get_due_jobs() if d["id"] == job_id)
        assert sched._process_due_job(dict(due, execution_id=execution_id), None, None, False)
        run = runs[-1]
        if rung_tail == "crash" and held:
            assert sched._run_one_job_body(run) is False
            assert get_job(job_id)["repeat"]["completed"] == 1, "a crashed rung must not count"
            return
        if rung_tail == "worker" and held:
            # A rung whose restart-safe worker died is recovered as an unknown outcome.
            monkeypatch.setattr(
                sched, "get_execution", lambda *_a, **_kw: {"status": "unknown", "error": "worker died"})
            from cron.scheduler_worker_failure import record_unknown_worker_outcome
            assert record_unknown_worker_outcome(run)
            assert get_job(job_id)["repeat"]["completed"] == 1, "a dead-worker rung must not count"
            return
        if rung_tail == "ownership_lost" and held:
            # A rung cancelled at the transport (dashboard drain) is recorded as interrupted.
            import threading
            cancelled = threading.Event()
            cancelled.set()
            monkeypatch.setattr(sched, "run_job", lambda *_a, **_kw: (True, "out", "done", None))
            assert sched._run_one_job_body(run, transport_cancel=cancelled) is True
            j = get_job(job_id)
            assert j["last_error"] == sched._OWNERSHIP_LOST_INTERRUPTED
            assert j["repeat"]["completed"] == 1, "an interrupted rung must not count"
            return
        run["_model_unreachable"] = True
        held.append(ur.will_retry(run))
        assert finish_completed_run(
            sched._RunDelivery(job=run, success=False, error="ConnectError: dns"),
            run["fire_claim"]["by"], execution_id)
        assert get_job(job_id)["repeat"]["completed"] == 1, "only the occurrence itself counts"

    j = get_job(job_id)
    assert j["state"] == "scheduled" and j.get(ur.STATE_KEY) is None
    assert datetime.fromisoformat(j["next_run_at"]) - clock[0] > timedelta(hours=23)
    # A rung on the last slot no longer completes the job, so its notice is held as well.
    assert held == [True, True, True, False]
    # But a rung whose limit was edited down to the count does retire the job: send its notice.
    assert not ur.will_retry(dict(runs[1], repeat={"times": 1, "completed": 1}))


def test_no_reply_fallback_chain_runtimeerror_is_unreachable(tmp_cron_home):
    """Bug #1437 regression: when ALL providers in the fallback chain fail (e.g. because
    ALL_PROXY points to a dead SOCKS5 port), the turn terminates with a RuntimeError
    whose message contains the "No reply" / "fallback chain" explainer text.  The run
    made zero completed API calls, so it is spend-neutral and eligible for the re-run
    ladder — but the pre-fix ``is_model_unreachable_failure`` only checked
    ``_is_transient_provider_resolve_error``, which does not match a bare RuntimeError.
    This locked out the 5/15/30 min automatic re-run, and the daily reflection was
    silently lost (2026-10-20 designer-daily-reflection gap).

    Locks:
      - RuntimeError with "No reply" explainer text + zero API calls => unreachable
      - RuntimeError with "fallback chain" text + zero API calls => unreachable
      - Same messages with non-zero API calls => NOT unreachable (has side effects)
      - Unrelated RuntimeError with similar wording but not the specific pattern => NOT unreachable
    """
    zero_spend = SimpleNamespace(session_api_calls=0)
    spent = SimpleNamespace(session_api_calls=3)

    # The exact RuntimeError the cron scheduler raises via _final_response_from_result
    no_reply_exc = RuntimeError(
        "⚠️ No reply: every provider in the fallback chain kept failing over, "
        "so the turn stopped instead of retrying forever. Send `continue` or switch provider."
    )
    fallback_chain_exc = RuntimeError(
        "RuntimeError: ⚠️ No reply: every provider in the fallback chain kept failing over"
    )

    # Both should be classified as model-unreachable at zero spend
    assert ur.is_model_unreachable_failure(no_reply_exc, zero_spend) is True
    assert ur.is_model_unreachable_failure(fallback_chain_exc, zero_spend) is True
    # Without agent (None) — same result (session_api_calls defaults to 0)
    assert ur.is_model_unreachable_failure(no_reply_exc) is True

    # With API spend, these are NOT model-unreachable (side effects may exist)
    assert ur.is_model_unreachable_failure(no_reply_exc, spent) is False
    assert ur.is_model_unreachable_failure(fallback_chain_exc, spent) is False

    # Unrelated RuntimeError that merely mentions "reply" but not the specific pattern
    assert ur.is_model_unreachable_failure(
        RuntimeError("The API replied with an error code 500")) is False
    assert ur.is_model_unreachable_failure(
        RuntimeError("Chain of thought was interrupted")) is False

    # The classified failure drives the real bookkeeping ladder
    job_id = create_job("designer-daily-reflection", "every 24h")["id"]
    now = datetime.now(UTC)
    for i, delay in enumerate(ur.RETRY_DELAYS_SECONDS):
        assert mark_job_run(
            job_id, False,
            "RuntimeError: ⚠️ No reply: every provider in the fallback chain kept failing over",
            model_unreachable=True,
        )
        j = get_job(job_id)
        nxt = datetime.fromisoformat(j["next_run_at"])
        assert timedelta(0) < nxt - now <= timedelta(seconds=delay + 120), (
            f"attempt {i}: expected retry ~{delay}s out, got {nxt - now}")
        assert j[ur.STATE_KEY]["attempt"] == i + 1


def test_unsupportedprotocol_and_proxyerror_are_transient():
    """Bug #1437: httpx raises ``UnsupportedProtocol`` when ALL_PROXY points to a SOCKS5
    proxy without python-socks installed, and ``ProxyError`` for proxy-tunnel failures.
    These must be recognised as transient network errors by the preflight classifier
    so the unreachable-model re-run ladder engages."""
    from cron.scheduler_preflight import _is_transient_provider_resolve_error

    # UnsupportedProtocol: raised by httpx when proxy protocol is unsupported
    exc_up = _make_exc("UnsupportedProtocol", "No supported protocol for socks5://127.0.0.1:10020")
    assert _is_transient_provider_resolve_error(exc_up) is True

    # ProxyError: raised by httpx/aiohttp for proxy-level failures
    exc_proxy = _make_exc("ProxyError", "Tunnel connection failed: 407 Proxy Authentication Required")
    assert _is_transient_provider_resolve_error(exc_proxy) is True

    # Existing types still work
    assert _is_transient_provider_resolve_error(
        _make_exc("APIConnectionError", "Connection error.")) is True
    assert _is_transient_provider_resolve_error(
        _make_exc("ValueError", "bad input")) is False


def _make_exc(type_name: str, message: str) -> BaseException:
    """Create an exception with the given type name for classifier testing."""
    exc_cls = type(type_name, (Exception,), {})
    return exc_cls(message)
