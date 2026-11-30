"""Dispatcher subprocess: submit one claim to its profile owner; never run an agent."""
# Spawned as a bare ``sys.executable -m``: in a PM install that interpreter carries no dependencies
# until hermes_bootstrap selects the committed environment, so it must be the first import.
try:
    import hermes_bootstrap
except ModuleNotFoundError as exc:
    if exc.name != "hermes_bootstrap":
        raise

import asyncio
import os
from contextlib import suppress
from pathlib import Path
import sys
import time

# A worker the dispatcher spawns while `hermes update` drains the owner (or while the new owner is
# still starting) waits for it instead of exiting: the condition is the host's, not the card's, and
# a failed exit here spends the card's failure budget on an update window. Nothing is submitted
# until an owner is ready, so waiting can never run the claim twice.
OWNER_WAIT_S = 180.0
_TRANSIENT_OWNER_STATES = frozenset({'draining', 'starting'})
# Past the board lock wait: the owner's session setup and receipt before and after the write.
ADMISSION_ANSWER_MARGIN_S = 60.0


def admission_answer_budget():
    """Seconds to wait for ``kanban.run``'s answer: the longest the owner's admission write can
    wait on the board lock (``write_txn`` retries ``BEGIN IMMEDIATE`` ``_BUSY_MAX_RETRIES`` times,
    each under the busy timeout) plus ``ADMISSION_ANSWER_MARGIN_S``."""
    from hermes_cli import kanban_db_connect
    lock_wait = (kanban_db_connect._BUSY_MAX_RETRIES + 1) * kanban_db_connect._resolve_busy_timeout_ms() / 1000
    return lock_wait + ADMISSION_ANSWER_MARGIN_S


# A transient owner blip before anything is submitted is retried on a bounded ladder: the worker
# exits because the owner is really refusing, not because a restart window caught the dial.
_DIAL_RETRY_ATTEMPTS = 3
_DIAL_RETRY_DELAY_S = 2.0
# Bounded resilience for receipt polling after ``kanban.run`` is accepted: a transient gateway
# blip must not kill a worker whose run the owner already admitted (that exit parked the card and
# delayed it ~2h until give_up). A failed poll is retried on a fresh owner connection, always with
# the accepted run's own session_id/admission_id — ``kanban.run`` is never resent (the owner may
# already have admitted; a resend asks it to admit again) and there is no local fallback (the
# owner owns the run). Past the bound the worker exits and the owner's TTL reclaim retains the
# run, exactly like an ``unknown`` receipt.
_RECEIPT_POLL_FAILURE_BUDGET = 5
_RECEIPT_POLL_RETRY_DELAY_S = 2.0
_RECEIPT_POLL_EXHAUSTED = 'Kanban receipt polling exhausted its retries; execution retained by owner'


async def run(params, board_db):
    from hermes_cli.gateway_client import connect_gateway, GatewayClientError, GatewayUnavailableError
    if os.environ.get('HERMES_TUI_GATEWAY_URL'):
        raise GatewayClientError('Kanban requires the assigned local profile owner')
    deadline = time.monotonic() + OWNER_WAIT_S
    # Only the dial is retried here, and only while nothing is submitted: a retry before
    # ``kanban.run`` is answered can never run the claim twice. Every error from the claim itself
    # (the admission answer, receipt polling) is that claim's outcome and escapes untouched — an
    # ambiguous admission is never re-submitted.
    attempts = 0
    while True:
        cm = connect_gateway()
        try:
            client = await cm.__aenter__()
        except GatewayUnavailableError as exc:
            if exc.state not in _TRANSIENT_OWNER_STATES or time.monotonic() >= deadline:
                raise
            await asyncio.sleep(1)
        except GatewayClientError:
            attempts += 1
            if attempts > _DIAL_RETRY_ATTEMPTS or time.monotonic() >= deadline:
                raise
            await asyncio.sleep(_DIAL_RETRY_DELAY_S)
        else:
            # kanban.run subscribes this socket to the card's session, but only receipts matter
            # here: discard the turn's events, or they fill the client's bounded queue and its
            # reader stops, with the next receipt behind it.
            drain = asyncio.create_task(_discard(client.events))
            try:
                return await _submit_claim(client, params, board_db)
            finally:
                drain.cancel()
                with suppress(Exception):
                    await cm.__aexit__(*sys.exc_info())


async def _discard(events):
    while True:
        await events.get()


async def _submit_claim(client, params, board_db):
    from hermes_cli.gateway_client import GatewayClientError
    db = str(await asyncio.to_thread(Path(board_db).resolve))
    # The owner answers only after it checks the claim and writes its ``owner_admitted`` marker
    # in one board write transaction. The board (the cross-profile dispatch bus) can make that
    # wait out its busy timeout, so the 30 s default left the owner admitting an attempt whose
    # submitter had exited (the later-bound worker's submitter-liveness watcher ended it, and the
    # admission was left ``unknown``). The wait is still finite: once the marker commits,
    # ``enforce_max_runtime`` and TTL reclaim skip the run (``owner_reclaim_paused``), so an owner
    # that stalls after admitting is bounded only here. A hang-up fails the wait sooner.
    accepted = await client.rpc('kanban.run', _timeout=admission_answer_budget(), **dict(params, db=db))
    sid, receipt = accepted['session_id'], accepted['receipt']
    print(f'Session: {sid}', file=sys.stderr)
    receipt = await _await_receipt(client, sid, receipt)
    if receipt['status'] == 'unknown':
        raise GatewayClientError('Kanban execution unknown; retained by owner')
    from gateway.session_kanban import worker_result
    result = worker_result(board_db, params)
    # The attempt's reply ends the log, as a one-shot worker's did: crash diagnostics quote it.
    if result.get('last_output'):
        print(result['last_output'])
    return result.get('exit_code', 1)


async def _await_receipt(client, sid, receipt):
    """Poll the accepted run's receipt, surviving gateway blips (bug 2263): one lost poll, or a
    socket the restart dropped, is retried on a fresh owner connection with the same
    ``session_id``/``admission_id``. ``kanban.run`` is never resent and there is no local session
    fallback; past the bounded budget the wait ends with the run retained by the owner, the same
    outcome an ``unknown`` receipt books."""
    from hermes_cli.gateway_client import connect_gateway, GatewayClientError, GatewayRPCError
    from websockets.exceptions import ConnectionClosed
    blips = (GatewayClientError, ConnectionClosed, OSError, TimeoutError)
    spent = 0
    live_cm = None  # a reconnect's own context, exited here so its reader task never leaks
    try:
        while True:
            try:
                while receipt['status'] not in {'terminal', 'unknown'}:
                    await asyncio.sleep(.2)
                    receipt = await client.rpc('prompt.receipt', session_id=sid,
                                               admission_id=receipt['admission_id'])
                return receipt
            except GatewayRPCError:
                raise  # the owner answered and refused: the claim's outcome, never a blip
            except blips as exc:
                spent += 1
                if spent > _RECEIPT_POLL_FAILURE_BUDGET:
                    raise GatewayClientError(_RECEIPT_POLL_EXHAUSTED) from exc
                await asyncio.sleep(_RECEIPT_POLL_RETRY_DELAY_S)
                if isinstance(exc, TimeoutError):
                    # The answer was lost in transit; the socket may be alive — poll it again.
                    continue
                # Whatever socket just failed is closed before a fresh dial: a reconnect's own
                # context closes its own, and the caller's is closed here (its context, run(),
                # still exits normally — a second close on a closed socket is a no-op).
                if live_cm is not None:
                    with suppress(Exception):
                        await live_cm.__aexit__(None, None, None)
                    live_cm = None
                else:
                    with suppress(Exception):
                        await client.websocket.close()
                client = None
                while client is None:
                    cm = connect_gateway()
                    try:
                        client = await cm.__aenter__()
                    except blips as exc:
                        # A dial that fails while the owner is down spends the same budget, so a
                        # host that stays unreachable ends the wait instead of polling forever.
                        spent += 1
                        if spent > _RECEIPT_POLL_FAILURE_BUDGET:
                            raise GatewayClientError(_RECEIPT_POLL_EXHAUSTED) from exc
                        await asyncio.sleep(_RECEIPT_POLL_RETRY_DELAY_S)
                    else:
                        live_cm = cm
    finally:
        if live_cm is not None:
            with suppress(Exception):
                await live_cm.__aexit__(None, None, None)


def main():
    # The dead-worker sweep books this process's exit from the trailer in its log (it never
    # reaps us), so every exit path writes it — the same contract as a quiet one-shot worker.
    from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER
    rc = 1
    try:
        rc = _submit()
    finally:
        print(f'\n{KANBAN_WORKER_EXIT_TRAILER}{int(rc)}', file=sys.stderr, flush=True)
    return rc


def _submit():
    try:
        params = {'board': os.environ['HERMES_KANBAN_BOARD'], 'task_id': os.environ['HERMES_KANBAN_TASK'],
            'run_id': int(os.environ['HERMES_KANBAN_RUN_ID']), 'claim_lock': os.environ['HERMES_KANBAN_CLAIM_LOCK']}
        board_db = os.environ['HERMES_KANBAN_DB']
        # Owner startup must never inherit this worker's task/tool/goal identity.
        for key in list(os.environ):
            # The busy timeout is a host tuning knob, not task identity: the answer budget reads it.
            if key.startswith('HERMES_KANBAN_') and key not in ('HERMES_KANBAN_HOME', 'HERMES_KANBAN_BUSY_TIMEOUT_MS'):
                os.environ.pop(key)
        for key in ('HERMES_SESSION_SOURCE', 'HERMES_TENANT', 'TERMINAL_CWD'):
            os.environ.pop(key, None)
        return asyncio.run(run(params, board_db))
    except (KeyError, ValueError, OSError) as exc:
        print(f'Kanban owner refused: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
