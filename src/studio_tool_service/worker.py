"""
The main loop: take the next job from Redis, run it, repeat. One job at a time.

Beside it, a second loop takes short requests from their own queue (QUICK_TOOLS, e.g. lessons the author asked
to have written again), so they never wait behind a long job such as a recording being transcribed. It works the
same way, with its own lists.

The sherab plugin adds jobs to the queue as "<tool>:<job id>", e.g. "course_from_recording:3f2c...".
A job being worked on sits in a second list, so if the service stops halfway it is put back in the
queue on the next start, and the tool continues from the last finished step.

A job that has to wait (Studio restarting, or failing on that one job) is set aside in a sorted set until
it is due again, longer each time, so the other jobs carry on meanwhile. After a number of tries the tool
gives up on it and tells the author; while even that has to wait, the job keeps coming back.
"""

import dataclasses
import logging
import signal
import threading
import time
from typing import Callable, Dict

import redis

from . import config, course_from_recording
from .errors import TryLater

log = logging.getLogger("studio_tool_service")

# Tool name -> function that runs one job of that tool.
TOOLS: Dict[str, Callable[[str, config.Settings], None]] = {
    "course_from_recording": course_from_recording.run,
}
# Tool name -> function that runs one short request of that tool, from the quick queue.
QUICK_TOOLS: Dict[str, Callable[[str, config.Settings], None]] = {
    "course_from_recording": course_from_recording.rewrite,
}
# Tool name -> function that gives up on a job that kept having to wait: (job id, settings, reason). It raises
# TryLater if it can't tell the author yet either.
GIVE_UP: Dict[str, Callable[[str, config.Settings, str], None]] = {
    "course_from_recording": course_from_recording.give_up,
}

WAIT_SECONDS = 5
# How long a job that has to wait is set aside, by try; the last one repeats. Long enough to see Studio
# through a restart or a deploy before giving up (about 48 minutes in all).
RETRY_DELAYS = (30, 60, 120, 300, 600, 900)
GIVE_UP_AFTER = 8  # tries


def recover_unfinished(client, settings: config.Settings) -> None:
    """Put jobs left in progress by a previous run back at the front of the queue."""
    while True:
        item = client.lmove(settings.processing_queue, settings.queue, "RIGHT", "RIGHT")
        if item is None:
            return
        log.warning("Re-queued unfinished job %s", item)


def run(item: str, settings: config.Settings, tools: Dict[str, Callable] = None) -> None:
    tools = TOOLS if tools is None else tools
    tool, _, job_id = item.partition(":")
    if tool not in tools or not job_id:
        log.error("Skipping %r: unknown tool or no job id", item)
        return
    log.info("Starting %s job %s", tool, job_id)
    tools[tool](job_id, settings)
    log.info("Finished %s job %s", tool, job_id)


def requeue_due(client, settings: config.Settings) -> None:
    """Put the jobs set aside whose time has come back at the end of the queue."""
    for item in client.zrangebyscore(settings.later_queue, "-inf", time.time()):
        # Queued before it leaves the set, so a stop in between can only run it twice, never lose it.
        client.lpush(settings.queue, item)
        client.zrem(settings.later_queue, item)


def give_up(item: str, settings: config.Settings, reason: TryLater) -> bool:
    """Ask the job's tool to give up on it. False if that has to wait too, so the job must keep coming back."""
    tool, _, job_id = item.partition(":")
    if tool not in GIVE_UP:
        return False
    try:
        GIVE_UP[tool](job_id, settings, str(reason))
    except TryLater as error:
        log.warning("Job %s: can't give up on it yet (%s)", item, error)
        return False
    except Exception:  # noqa: BLE001 - one failed job must not stop the service
        log.exception("Job %s: giving up on it failed; it is dropped", item)
        return True
    log.error("Job %s: gave up after %s tries (%s)", item, GIVE_UP_AFTER, reason)
    return True


def set_aside(client, settings: config.Settings, item: str, reason: TryLater) -> None:
    """A job that has to wait: try it again in a while (longer each time), or give up after too many tries."""
    tries = client.hincrby(settings.tries_key, item, 1)
    if tries >= GIVE_UP_AFTER and give_up(item, settings, reason):
        client.hdel(settings.tries_key, item)
        return
    delay = RETRY_DELAYS[min(tries, len(RETRY_DELAYS)) - 1]
    log.warning("Job %s has to wait (%s); trying again in %s s (try %s)", item, reason, delay, tries)
    client.zadd(settings.later_queue, {item: time.time() + delay})


def process_next(client, settings: config.Settings, tools: Dict[str, Callable] = None) -> bool:
    """Wait a few seconds for a job and run it (with ``tools``, the main queue's by default). False if none came."""
    requeue_due(client, settings)
    item = client.blmove(settings.queue, settings.processing_queue, WAIT_SECONDS, "RIGHT", "LEFT")
    if item is None:
        return False
    try:
        run(item, settings, tools)
    except TryLater as reason:
        # Set aside before it leaves the processing list, so it is never lost; the job continues from its last
        # finished step when it comes back. Meanwhile the next job runs.
        set_aside(client, settings, item, reason)
        client.lrem(settings.processing_queue, 1, item)
        return True
    except Exception:  # noqa: BLE001 - one failed job must not stop the service
        log.exception("Job %s failed", item)
    client.hdel(settings.tries_key, item)
    client.lrem(settings.processing_queue, 1, item)
    return True


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = config.load()
    # The socket must stay open longer than a blocking wait for a job, or the wait itself times out.
    client = redis.Redis.from_url(settings.redis_url, decode_responses=True, socket_timeout=WAIT_SECONDS + 10)

    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    # `docker stop` sends SIGTERM: stop between jobs. A job cut off halfway is re-queued on restart.
    signal.signal(signal.SIGTERM, stop)

    def serve(lane: config.Settings, tools: Dict[str, Callable]) -> None:
        lane_client = redis.Redis.from_url(lane.redis_url, decode_responses=True, socket_timeout=WAIT_SECONDS + 10)
        recover_unfinished(lane_client, lane)
        log.info("Waiting for jobs on %s", lane.queue)
        while not stopping:
            try:
                process_next(lane_client, lane, tools)
            except redis.RedisError:
                log.exception("Redis failed on %s; trying again shortly", lane.queue)
                time.sleep(WAIT_SECONDS)

    # The quick queue in a thread of its own: its requests are calls to the AI model and Studio, light enough to
    # run beside a long job.
    quick = threading.Thread(
        target=serve, args=(dataclasses.replace(settings, queue=settings.quick_queue), QUICK_TOOLS), daemon=True
    )
    quick.start()
    recover_unfinished(client, settings)
    log.info("Waiting for jobs on %s", settings.queue)
    while not stopping:
        process_next(client, settings)
    quick.join(timeout=WAIT_SECONDS + 1)
    log.info("Stopped")


if __name__ == "__main__":
    main()
