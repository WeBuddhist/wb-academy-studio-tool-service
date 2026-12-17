"""
The sherab plugin's API for this tool (course_from_recording/views_service.py on the Studio side).
The service trusts nothing in the queue entry but the job id; everything else is read from here.
"""

import logging
import time
from typing import Optional

import requests

from ..errors import TryLater

log = logging.getLogger(__name__)


class JobGone(Exception):
    """Studio has no such job (e.g. it was deleted), so there is nothing to do."""


class JobStopped(Exception):
    """Studio refused a report: the job is no longer running, e.g. the author started over ("cancelled")."""

    def __init__(self, job_id: str, status: Optional[str]):
        super().__init__(f"job {job_id} is {status or 'not running'}")
        self.status = status


class StudioUnavailable(TryLater):
    """Studio could not be reached, or kept answering with a server error, after a few tries."""


class TokenRefused(TryLater):
    """
    Studio refused the service's token (401/403): SERVICE_TOKEN here and STUDIO_TOOL_SERVICE["TOKEN"] in Studio
    don't match. Not the job's fault, and Studio can't be told either, so the job waits on the queue until the
    settings are fixed.
    """


# Answers worth trying again: Studio busy or restarting. Anything else (e.g. 400) is a bug and is raised.
TRANSIENT = {429, 500, 502, 503, 504}
REFUSED_TOKEN = {401, 403}
RETRY_DELAYS = (2, 5, 10)  # seconds between tries
WRITE_TIMEOUT = 600  # writing a long course into Studio (copying the audio, creating the pages)


class Studio:
    def __init__(self, cms_url: str, token: str, session: Optional[requests.Session] = None):
        self.base = f"{cms_url}/api/course-from-recording/v1/service/jobs"
        self.session = session or requests.Session()
        self.session.headers["X-Service-Token"] = token

    def send(
        self, method: str, job_id: str, attempts: int, path: str = "", timeout: float = 30, **kwargs
    ) -> requests.Response:
        """One request, tried again after a short wait while Studio is unreachable or busy."""
        url = f"{self.base}/{job_id}/{path}"
        for attempt in range(attempts):
            try:
                resp = self.session.request(method, url, timeout=timeout, **kwargs)
            except (requests.ConnectionError, requests.Timeout) as error:
                problem = str(error)
            else:
                if resp.status_code not in TRANSIENT:
                    return resp
                problem = f"HTTP {resp.status_code}"
            if attempt + 1 < attempts:
                time.sleep(RETRY_DELAYS[min(attempt, len(RETRY_DELAYS) - 1)])
        raise StudioUnavailable(f"Studio did not answer {method} for job {job_id}: {problem}")

    def job(self, job_id: str) -> dict:
        resp = self.send("GET", job_id, attempts=len(RETRY_DELAYS) + 1)
        if resp.status_code == 404:
            raise JobGone(job_id)
        self._check_token(job_id, resp)
        resp.raise_for_status()
        return resp.json()

    def prayer_texts(self, job_id: str) -> list:
        """The texts of the prayers recited in the recording, from the author's files: [{"name", "text"}]."""
        resp = self.send("GET", job_id, attempts=len(RETRY_DELAYS) + 1, path="prayers/")
        self._check(job_id, resp)
        return resp.json()

    def report(self, job_id: str, attempts: int = len(RETRY_DELAYS) + 1, **fields) -> None:
        """
        Status, progress, results, ... A refused report (the job was started over, deleted or is no longer
        running) stops the job; Studio being unreachable raises StudioUnavailable, so the job runs again later.
        """
        resp = self.send("PATCH", job_id, attempts=attempts, json=fields)
        self._check(job_id, resp)

    def write_course(self, job_id: str, lessons: dict) -> dict:
        """
        The lesson clips are cut (``lessons``: lesson id -> {"tracks": {track: path in the job folder}}): Studio
        copies them to the public bucket and writes the course. Writing takes a while, hence the long wait;
        asking again is safe, since Studio answers a course already written as it is. Returns Studio's answer,
        {"status": "course_ready" | "failed", ...}.
        """
        resp = self.send("POST", job_id, attempts=len(RETRY_DELAYS) + 1, path="course/", timeout=WRITE_TIMEOUT,
                         json={"lessons": lessons})
        self._check(job_id, resp)
        return resp.json()

    def rewritten(self, job_id: str, request_id: str, **answer) -> None:
        """
        The answer to the author's request ``request_id`` to combine or split lessons: ``lessons=`` the ones the AI
        wrote (one per part), or ``error=`` why it couldn't. Raises JobStopped if Studio no longer waits for it
        (e.g. the author started over).
        """
        resp = self.send("POST", job_id, attempts=len(RETRY_DELAYS) + 1, path="rewritten/",
                         json={"id": request_id, **answer})
        self._check(job_id, resp)

    @staticmethod
    def _check_token(job_id: str, resp: requests.Response) -> None:
        if resp.status_code in REFUSED_TOKEN:
            raise TokenRefused(f"Studio refused the service token for job {job_id} (HTTP {resp.status_code})")

    @classmethod
    def _check(cls, job_id: str, resp: requests.Response) -> None:
        if resp.status_code == 404:
            raise JobGone(job_id)
        cls._check_token(job_id, resp)
        if resp.status_code == 409:
            try:
                status = resp.json().get("status")
            except ValueError:
                status = None
            raise JobStopped(job_id, status)
        resp.raise_for_status()


class Progress:
    """
    Reports a step's progress (0-100) to Studio, at most every few seconds and only when it moved.
    ``start``/``end``: the share of the step this part covers, e.g. 0.1-1.0 after getting the recording ready.
    """

    def __init__(self, studio: Studio, job_id: str, start: float = 0.0, end: float = 1.0, every_seconds: float = 3.0):
        self.studio, self.job_id, self.every = studio, job_id, every_seconds
        self.start, self.end = start, end
        self.last_sent, self.last_time = -1, 0.0

    def __call__(self, done: float) -> None:
        percent = max(0, min(100, int((self.start + (self.end - self.start) * done) * 100)))
        now = time.monotonic()
        if percent != self.last_sent and (percent == 100 or now - self.last_time >= self.every):
            # Progress is only for the author to watch: one try, and a missed report is not worth stopping
            # the job for (the next one catches up). A refused report still stops it.
            self.last_time = now
            try:
                self.studio.report(self.job_id, attempts=1, progress=percent)
            except StudioUnavailable as error:
                log.warning("Job %s: progress report skipped (%s)", self.job_id, error)
                return
            self.last_sent = percent
