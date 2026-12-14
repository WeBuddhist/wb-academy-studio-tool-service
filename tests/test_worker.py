import dataclasses

import pytest

from studio_tool_service import config, worker
from studio_tool_service.errors import TryLater

ENV = {
    "REDIS_URL": "redis://redis:6379/3",
    "QUEUE_NAME": "studio_tool_service:jobs",
    "S3_BUCKET": "bucket",
    "CMS_URL": "http://cms:8000/",
    "SERVICE_TOKEN": "secret",
}


class FakeRedis:
    """The few list commands the worker uses, on plain Python lists (index 0 = LEFT)."""

    def __init__(self):
        self.lists, self.sorted_sets, self.hashes = {}, {}, {}

    def _pop(self, name, side):
        items = self.lists.get(name, [])
        if not items:
            return None
        return items.pop(0 if side == "LEFT" else -1)

    def _push(self, name, side, item):
        items = self.lists.setdefault(name, [])
        items.insert(0 if side == "LEFT" else len(items), item)

    def lmove(self, src, dst, src_side, dst_side):
        item = self._pop(src, src_side)
        if item is not None:
            self._push(dst, dst_side, item)
        return item

    def blmove(self, src, dst, timeout, src_side, dst_side):
        return self.lmove(src, dst, src_side, dst_side)

    def lrem(self, name, count, item):
        self.lists[name].remove(item)

    def lpush(self, name, item):
        self._push(name, "LEFT", item)

    def zadd(self, name, mapping):
        self.sorted_sets.setdefault(name, {}).update(mapping)

    def zrangebyscore(self, name, low, high):
        members = self.sorted_sets.get(name, {})
        return [m for m, score in sorted(members.items(), key=lambda pair: pair[1]) if score <= high]

    def zrem(self, name, item):
        return int(self.sorted_sets.get(name, {}).pop(item, None) is not None)

    def hincrby(self, name, key, amount):
        values = self.hashes.setdefault(name, {})
        values[key] = values.get(key, 0) + amount
        return values[key]

    def hdel(self, name, key):
        return int(self.hashes.get(name, {}).pop(key, None) is not None)


@pytest.fixture
def settings():
    return config.load(ENV)


@pytest.fixture
def tools(monkeypatch):
    ran = []
    monkeypatch.setattr(worker, "TOOLS", {"course_from_recording": lambda job_id, _: ran.append(job_id)})
    return ran


def test_settings_are_read_from_the_environment(settings):
    assert settings.cms_url == "http://cms:8000"
    assert settings.processing_queue == "studio_tool_service:jobs:processing"


def test_transcription_keys_are_optional():
    settings = config.load({**ENV, "OPENROUTER_API_KEY": "key", "OPENROUTER_MODEL": "google/model"})
    assert (settings.monlam_api_key, settings.openrouter_api_key, settings.openrouter_model) == (
        "", "key", "google/model"
    )


def test_missing_settings_stop_the_service():
    with pytest.raises(SystemExit, match="S3_BUCKET"):
        config.load({**ENV, "S3_BUCKET": ""})


def test_the_quick_queue_has_its_own_lists_and_tools(settings, tools):
    quick = dataclasses.replace(settings, queue=settings.quick_queue)
    assert (quick.queue, quick.processing_queue) == ("studio_tool_service:jobs:quick",
                                                     "studio_tool_service:jobs:quick:processing")
    client = FakeRedis()
    client.lists[quick.queue] = ["course_from_recording:asked"]
    client.lists[settings.queue] = ["course_from_recording:long"]
    written = []

    assert worker.process_next(client, quick, {"course_from_recording": lambda job_id, _: written.append(job_id)})

    assert (written, tools) == (["asked"], [])  # the main queue's job is left for the main loop
    assert client.lists[settings.queue] == ["course_from_recording:long"]


def test_runs_the_oldest_job_first(settings, tools):
    client = FakeRedis()
    client.lists[settings.queue] = ["course_from_recording:new", "course_from_recording:old"]

    assert worker.process_next(client, settings)
    assert tools == ["old"]
    assert client.lists[settings.processing_queue] == []


def test_a_failed_job_does_not_stop_the_service(settings, monkeypatch):
    def fail(job_id, _):
        raise RuntimeError("boom")

    monkeypatch.setattr(worker, "TOOLS", {"course_from_recording": fail})
    client = FakeRedis()
    client.lists[settings.queue] = ["course_from_recording:a"]

    assert worker.process_next(client, settings)
    assert client.lists[settings.processing_queue] == []


def test_unfinished_jobs_go_back_to_the_front_of_the_queue(settings, tools):
    client = FakeRedis()
    client.lists[settings.queue] = ["course_from_recording:waiting"]
    client.lists[settings.processing_queue] = ["course_from_recording:interrupted"]

    worker.recover_unfinished(client, settings)
    worker.process_next(client, settings)

    assert tools == ["interrupted"]


def test_unknown_tools_are_skipped(settings, tools):
    client = FakeRedis()
    client.lists[settings.queue] = ["no_such_tool:a"]

    assert worker.process_next(client, settings)
    assert tools == []


@pytest.fixture
def clock(monkeypatch):
    """worker.time.time, moved on by hand."""
    now = {"t": 1000.0}
    monkeypatch.setattr(worker.time, "time", lambda: now["t"])
    return now


@pytest.fixture
def waiting(monkeypatch):
    """Every job has to wait, and the tool's give-up calls are recorded."""
    ran, gave_up = [], []

    def studio_down(job_id, _):
        ran.append(job_id)
        raise TryLater("Studio answered 500")

    monkeypatch.setattr(worker, "TOOLS", {"course_from_recording": studio_down})
    monkeypatch.setattr(worker, "GIVE_UP", {"course_from_recording": lambda job_id, _, reason: gave_up.append(job_id)})
    return ran, gave_up


def test_a_job_that_has_to_wait_is_set_aside_and_the_next_job_runs_at_once(settings, clock, monkeypatch):
    ran = []

    def tool(job_id, _):
        ran.append(job_id)
        if job_id == "stuck":
            raise TryLater("Studio answered 500")

    monkeypatch.setattr(worker, "TOOLS", {"course_from_recording": tool})
    monkeypatch.setattr(worker.time, "sleep", lambda seconds: pytest.fail("the worker must not sleep"))
    client = FakeRedis()
    client.lists[settings.queue] = ["course_from_recording:next", "course_from_recording:stuck"]

    worker.process_next(client, settings)
    worker.process_next(client, settings)

    assert ran == ["stuck", "next"]
    # Not lost: set aside until it is due, and off the processing list.
    assert client.sorted_sets[settings.later_queue] == {"course_from_recording:stuck": 1030.0}
    assert client.lists[settings.processing_queue] == []


def test_a_job_set_aside_comes_back_once_it_is_due(settings, clock, tools):
    client = FakeRedis()
    client.sorted_sets[settings.later_queue] = {"course_from_recording:later": 1030.0}

    assert not worker.process_next(client, settings)  # not due yet
    clock["t"] = 1030.0
    assert worker.process_next(client, settings)

    assert tools == ["later"]
    assert client.sorted_sets[settings.later_queue] == {}


def test_each_wait_is_longer_and_the_tool_gives_up_after_too_many(settings, clock, waiting):
    ran, gave_up = waiting
    client = FakeRedis()
    item = "course_from_recording:stuck"
    delays = []
    for _ in range(worker.GIVE_UP_AFTER - 1):
        client.lists[settings.queue] = [item]
        worker.process_next(client, settings)
        delays.append(client.sorted_sets[settings.later_queue].pop(item) - clock["t"])

    assert delays == [30, 60, 120, 300, 600, 900, 900]
    assert gave_up == []

    client.lists[settings.queue] = [item]
    worker.process_next(client, settings)

    assert gave_up == ["stuck"]
    assert item not in client.sorted_sets[settings.later_queue]  # not tried again
    assert item not in client.hashes[settings.tries_key]  # a later Retry starts counting afresh


def test_a_job_that_cannot_be_given_up_on_yet_keeps_coming_back(settings, clock, waiting, monkeypatch):
    def studio_still_down(job_id, _, reason):
        raise TryLater("Studio is still down")

    monkeypatch.setattr(worker, "GIVE_UP", {"course_from_recording": studio_still_down})
    client = FakeRedis()
    item = "course_from_recording:stuck"
    client.hashes[settings.tries_key] = {item: worker.GIVE_UP_AFTER - 1}
    client.lists[settings.queue] = [item]

    worker.process_next(client, settings)

    assert client.sorted_sets[settings.later_queue] == {item: clock["t"] + worker.RETRY_DELAYS[-1]}


def test_a_job_that_runs_to_the_end_forgets_its_earlier_waits(settings, tools):
    client = FakeRedis()
    item = "course_from_recording:recovered"
    client.hashes[settings.tries_key] = {item: 3}
    client.lists[settings.queue] = [item]

    worker.process_next(client, settings)

    assert client.hashes[settings.tries_key] == {}
