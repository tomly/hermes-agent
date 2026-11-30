"""Bug 2263: a kanban worker whose run the owner already accepted must survive gateway blips.

The crash that parked a chase card ~2h until give_up: ``connect_gateway``'s
``except (OSError, TimeoutError)`` covered the whole ``yield`` body, so the worker's OWN receipt
poll failures surfaced as the lie ``Gateway connection failed; no local fallback`` — read by the
worker's submitter as "nothing was submitted" — and the worker exited while the owner went on
running the admitted attempt. The conversion is dial-only now, and the accepted run's receipt is
polled on a bounded retry ladder that reconnects with the accepted run's own
session_id/admission_id: ``kanban.run`` is never resent, an ambiguous admission is never
resubmitted, and there is no local fallback.
"""
import asyncio
from contextlib import asynccontextmanager

import pytest

from hermes_cli import gateway_client, kanban_worker_client
from hermes_cli.gateway_client import GatewayClientError, GatewayRPCError

ACCEPTED = {'session_id': 's1', 'receipt': {'status': 'queued', 'admission_id': 'a1'}}
TERMINAL = {'status': 'terminal', 'admission_id': 'a1'}


class _Client:
    """Scripted claim: one ``kanban.run`` outcome, then one outcome per ``prompt.receipt``."""

    def __init__(self, receipts, admission=ACCEPTED):
        self.receipts = list(receipts)
        self.admission = admission
        self.events = asyncio.Queue()
        self.calls = []  # (method, params), every verb in order
        self.closed = False
        self.websocket = self  # client.websocket.close() is the socket teardown

    async def close(self):
        self.closed = True

    async def rpc(self, method, **params):
        self.calls.append((method, params))
        if method == 'kanban.run':
            if isinstance(self.admission, BaseException):
                raise self.admission
            return self.admission
        outcome = self.receipts.pop(0) if self.receipts else TERMINAL
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _dials(*entries):
    """A ``connect_gateway`` stand-in: one CM per dial; an entry is a client to attach or a raise."""
    pending = list(entries)
    entered = []

    @asynccontextmanager
    async def connect_gateway():
        entered.append(True)
        entry = pending.pop(0)
        if isinstance(entry, BaseException):
            raise entry
        yield entry

    return connect_gateway, entered


@pytest.mark.asyncio
async def test_a_lost_receipt_poll_is_retried_and_the_claim_runs_once(monkeypatch, tmp_path):
    """The accepted run's first receipt poll is lost to a TimeoutError — the very failure the old
    boundary rewrote into 'Gateway connection failed; no local fallback' (the lie that killed the
    worker with an admitted run in flight). The poll is retried and the card closes; the claim
    itself was submitted exactly once."""
    client = _Client([TimeoutError('receipt answer lost'), TERMINAL])
    connect, entered = _dials(client)
    monkeypatch.setattr(gateway_client, 'connect_gateway', connect)
    monkeypatch.setattr(kanban_worker_client.asyncio, 'sleep', _no_sleep)
    monkeypatch.delenv('HERMES_TUI_GATEWAY_URL', raising=False)
    from gateway import session_kanban
    monkeypatch.setattr(session_kanban, 'worker_result', lambda *_: {'exit_code': 0})

    assert await kanban_worker_client.run({'task_id': 't1'}, str(tmp_path / 'kanban.db')) == 0
    assert len(entered) == 1  # the socket survived: no reconnect dial
    assert [method for method, _ in client.calls] == ['kanban.run', 'prompt.receipt', 'prompt.receipt']


@pytest.mark.asyncio
async def test_a_dropped_socket_reconnects_and_resumes_the_same_admission(monkeypatch, tmp_path):
    """The gateway drops the socket mid-poll: one fresh dial, and polling continues with the
    accepted run's own session_id/admission_id. ``kanban.run`` is never resent."""
    dropped = _Client([GatewayClientError('Gateway disconnected; turn outcome is unknown.')])
    fresh = _Client([TERMINAL])
    connect, entered = _dials(dropped, fresh)
    monkeypatch.setattr(gateway_client, 'connect_gateway', connect)
    monkeypatch.setattr(kanban_worker_client.asyncio, 'sleep', _no_sleep)
    monkeypatch.delenv('HERMES_TUI_GATEWAY_URL', raising=False)
    from gateway import session_kanban
    monkeypatch.setattr(session_kanban, 'worker_result', lambda *_: {'exit_code': 0})

    assert await kanban_worker_client.run({'task_id': 't1'}, str(tmp_path / 'kanban.db')) == 0
    assert len(entered) == 2  # exactly one reconnect
    assert dropped.closed  # the dead socket is torn down before the fresh dial
    # The fresh socket only polls the accepted identity; the claim is never resubmitted.
    assert fresh.calls == [('prompt.receipt', {'session_id': 's1', 'admission_id': 'a1'})]


@pytest.mark.asyncio
async def test_an_ambiguous_admission_is_never_resubmitted(monkeypatch, tmp_path):
    """``kanban.run``'s answer is lost after the owner may have admitted it: the worker fails with
    the raw TimeoutError (not a rewritten refusal) and never dials again — a resend would ask the
    owner to admit the attempt a second time."""
    lost = _Client([], admission=TimeoutError('admission answer lost'))
    connect, entered = _dials(lost)
    monkeypatch.setattr(gateway_client, 'connect_gateway', connect)
    monkeypatch.setattr(kanban_worker_client.asyncio, 'sleep', _no_sleep)
    monkeypatch.delenv('HERMES_TUI_GATEWAY_URL', raising=False)

    with pytest.raises(TimeoutError):
        await kanban_worker_client.run({'task_id': 't1'}, str(tmp_path / 'kanban.db'))
    assert len(entered) == 1  # no retry ladder: the admission is ambiguous, not absent
    assert [method for method, _ in lost.calls] == ['kanban.run']


@pytest.mark.asyncio
async def test_an_owner_refusal_is_the_claim_s_outcome_and_is_not_retried(monkeypatch, tmp_path):
    """The owner ANSWERED and refused (a bounded reason code): that is the claim's verdict, never
    a transport blip, so no reconnect dial spends the ladder on it."""
    refused = _Client([GatewayRPCError('not_found')])
    connect, entered = _dials(refused)
    monkeypatch.setattr(gateway_client, 'connect_gateway', connect)
    monkeypatch.setattr(kanban_worker_client.asyncio, 'sleep', _no_sleep)
    monkeypatch.delenv('HERMES_TUI_GATEWAY_URL', raising=False)

    with pytest.raises(GatewayRPCError):
        await kanban_worker_client.run({'task_id': 't1'}, str(tmp_path / 'kanban.db'))
    assert len(entered) == 1
    assert [method for method, _ in refused.calls] == ['kanban.run', 'prompt.receipt']


@pytest.mark.asyncio
async def test_the_receipt_ladder_is_bounded_and_ends_with_the_run_retained(monkeypatch, tmp_path):
    """A host that stays down ends the wait instead of polling forever: past the budget the
    worker exits 'retained by owner' (the same outcome an unknown receipt books) — and the
    admitted attempt is still the only one the owner ever saw."""
    sockets = [_Client([TimeoutError('lost')] * (kanban_worker_client._RECEIPT_POLL_FAILURE_BUDGET + 1))]
    connect, entered = _dials(*sockets)
    monkeypatch.setattr(gateway_client, 'connect_gateway', connect)
    monkeypatch.setattr(kanban_worker_client.asyncio, 'sleep', _no_sleep)
    monkeypatch.delenv('HERMES_TUI_GATEWAY_URL', raising=False)

    with pytest.raises(GatewayClientError) as ended:
        await kanban_worker_client.run({'task_id': 't1'}, str(tmp_path / 'kanban.db'))
    assert 'retained by owner' in str(ended.value)
    # Lost answers retry on the same socket: one dial, kanban.run once, then budget+1 polls.
    assert len(entered) == 1
    assert [method for method, _ in sockets[0].calls] == (
        ['kanban.run'] + ['prompt.receipt'] * (kanban_worker_client._RECEIPT_POLL_FAILURE_BUDGET + 1))


@pytest.mark.asyncio
async def test_a_host_that_stays_unreachable_spends_the_dial_budget_too(monkeypatch, tmp_path):
    """A socket the gateway dropped, with every fresh dial refused while the owner is down: each
    failed dial spends one unit of the same bounded budget, so the wait ends ('retained by
    owner') instead of polling forever — and ``kanban.run`` was still answered exactly once."""
    admitted = _Client([GatewayClientError('Gateway disconnected; turn outcome is unknown.')])
    connect, entered = _dials(admitted, *(
        [GatewayClientError('Gateway connection failed; no local fallback')]
        * kanban_worker_client._RECEIPT_POLL_FAILURE_BUDGET))
    monkeypatch.setattr(gateway_client, 'connect_gateway', connect)
    monkeypatch.setattr(kanban_worker_client.asyncio, 'sleep', _no_sleep)
    monkeypatch.delenv('HERMES_TUI_GATEWAY_URL', raising=False)

    with pytest.raises(GatewayClientError) as ended:
        await kanban_worker_client.run({'task_id': 't1'}, str(tmp_path / 'kanban.db'))
    assert 'retained by owner' in str(ended.value)
    assert len(entered) == kanban_worker_client._RECEIPT_POLL_FAILURE_BUDGET + 1
    assert [method for method, _ in admitted.calls] == ['kanban.run', 'prompt.receipt']


@pytest.mark.asyncio
async def test_a_transient_dial_refusal_before_anything_is_submitted_is_retried(monkeypatch, tmp_path):
    """The dial itself (pre-admission) is retried on a bounded ladder: nothing was submitted, so
    the retry can never run the claim twice — the old code exited on the first blip and spent the
    card's failure budget on a gateway restart window."""
    ready = _Client([TERMINAL])
    connect, entered = _dials(GatewayClientError('Gateway connection failed; no local fallback'), ready)
    monkeypatch.setattr(gateway_client, 'connect_gateway', connect)
    monkeypatch.setattr(kanban_worker_client.asyncio, 'sleep', _no_sleep)
    monkeypatch.delenv('HERMES_TUI_GATEWAY_URL', raising=False)
    from gateway import session_kanban
    monkeypatch.setattr(session_kanban, 'worker_result', lambda *_: {'exit_code': 0})

    assert await kanban_worker_client.run({'task_id': 't1'}, str(tmp_path / 'kanban.db')) == 0
    assert len(entered) == 2
    assert [method for method, _ in ready.calls] == ['kanban.run', 'prompt.receipt']


@pytest.mark.asyncio
async def test_a_body_timeout_is_not_rewritten_as_a_connection_failure(monkeypatch):
    """Locks the defect itself, at the boundary: the old conversion wrapped the whole ``yield``
    body, so a caller's own RPC deadline surfaced as 'Gateway connection failed; no local
    fallback' — the refusal a kanban worker prints before exiting with an admitted run in flight.
    Only the dial converts; the body's TimeoutError propagates untouched, and the socket still
    gets torn down."""
    import websockets.asyncio.client

    class _SilentSocket:
        """Answers nothing; every rpc rides out its budget."""
        subprotocol = None
        closed = False

        async def send(self, raw):
            pass

        def __aiter__(self):
            return self

        async def __anext__(self):
            await asyncio.get_running_loop().create_future()

        async def close(self):
            self.closed = True

    socket = _SilentSocket()

    async def fake_connect(url, subprotocols=None, **_):
        return socket

    monkeypatch.setattr(websockets.asyncio.client, 'connect', fake_connect)
    monkeypatch.setenv('HERMES_TUI_GATEWAY_URL', 'ws://127.0.0.1:1/api/ws')
    real_wait_for = asyncio.wait_for
    monkeypatch.setattr(asyncio, 'wait_for',
                        lambda fut, timeout: real_wait_for(fut, None if timeout is None else timeout / 1000))

    with pytest.raises(TimeoutError):
        async with gateway_client.connect_gateway() as client:
            await client.rpc('prompt.receipt', session_id='s', admission_id='a')
    assert socket.closed


@pytest.mark.asyncio
async def test_a_dial_failure_still_fails_as_the_bounded_connection_refusal(monkeypatch):
    """The narrowed boundary keeps the dial's conversion: an owner nobody can reach before any
    admission is still the bounded 'Gateway connection failed; no local fallback' verdict."""
    import websockets.asyncio.client

    async def refusing_connect(url, subprotocols=None, **_):
        raise OSError('connection refused')

    monkeypatch.setattr(websockets.asyncio.client, 'connect', refusing_connect)
    monkeypatch.setenv('HERMES_TUI_GATEWAY_URL', 'ws://127.0.0.1:1/api/ws')
    with pytest.raises(GatewayClientError, match='no local fallback'):
        async with gateway_client.connect_gateway():
            pass


async def _no_sleep(_seconds):
    return None
