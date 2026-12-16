from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterable
from contextlib import suppress
from typing import Any

import numpy as np
from PIL import Image

from localdive.interfaces import Shot
from localdive.session.duplex import DuplexSession, ScreenSampler
from localdive.session.events import Event


def wait_for(condition: Callable[[], bool], timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


class EventLog:
    def __init__(self, session: DuplexSession) -> None:
        self.events: list[Event] = []
        self._queue = session.bus.subscribe()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._collect, daemon=True)
        self._thread.start()

    def _collect(self) -> None:
        while not self._stop.is_set():
            with suppress(queue.Empty):
                self.events.append(self._queue.get(timeout=0.05))

    def close(self) -> None:
        self._stop.set()
        self._thread.join(1)

    def of(self, event_type: str) -> list[Event]:
        return [event for event in self.events if event.type == event_type]


class FakeBackend:
    def __init__(
        self,
        route: str = "answer",
        answer: Iterable[str] = ("Hello", " there."),
        block_run: bool = False,
    ) -> None:
        self.next_route = route
        self.answer_chunks = tuple(answer)
        self.block_run = block_run
        self.requests: list[str] = []
        self.routes: list[str] = []
        self.cancelled = threading.Event()
        self.run_started = threading.Event()
        self.contexts: list[tuple[dict[str, str], ...]] = []

    def set_context(self, context: tuple[dict[str, str], ...]) -> None:
        self.contexts.append(context)

    def route(self, text: str, shot: Shot | None = None) -> str:
        self.requests.append(text)
        return self.next_route

    def run(
        self,
        text: str,
        route: str,
        emit: Callable[[str, dict[str, Any]], None],
        confirm: Callable[[str, list[str]], str],
        cancelled: threading.Event,
    ) -> dict[str, Any]:
        self.routes.append(route)
        self.run_started.set()
        if self.block_run:
            while not cancelled.wait(0.01) and not self.cancelled.is_set():
                pass
            emit("command", {"id": "late", "kind": "click", "label": "Late click"})
            emit("result", {"id": "late", "ok": True})
            return {"ok": False, "summary": "Task stopped"}
        emit(
            "command",
            {"id": "c1", "kind": "click", "label": "Click Compose", "x": 40, "y": 50},
        )
        emit("pointer", {"x": 40, "y": 50, "label": "Click Compose"})
        emit("result", {"id": "c1", "ok": True})
        return {"ok": True, "summary": "Clicked Compose"}

    def answer(self, text: str, shot: Shot | None = None) -> Iterable[str]:
        return iter(self.answer_chunks)

    def cancel(self) -> None:
        self.cancelled.set()


class FakeRecorder:
    def __init__(self) -> None:
        self.on_chunk: Callable[[np.ndarray], None] | None = None
        self.opened = False

    def open(self) -> None:
        self.opened = True

    def close(self) -> None:
        self.opened = False

    def push(self, samples: np.ndarray) -> None:
        assert self.on_chunk is not None
        self.on_chunk(samples)


class FakeVad:
    def __init__(self) -> None:
        self.speech_detected = False
        self._outputs: queue.SimpleQueue[tuple[bool, list[np.ndarray]]] = queue.SimpleQueue()

    def next(self, detected: bool, segments: list[np.ndarray] | None = None) -> None:
        self._outputs.put((detected, segments or []))

    def feed(self, samples: np.ndarray) -> list[np.ndarray]:
        self.speech_detected, segments = self._outputs.get_nowait()
        return segments

    def reset(self) -> None:
        self.speech_detected = False


class FakeSTT:
    def __init__(self, *texts: str) -> None:
        self.texts = queue.SimpleQueue()
        for text in texts:
            self.texts.put(text)

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        return self.texts.get_nowait()


class FakeTTS:
    def __init__(self, block: bool = False) -> None:
        self.texts: list[str] = []
        self.stops = 0
        self.started = threading.Event()
        self._finish = threading.Event()
        if not block:
            self._finish.set()

    def speak(self, text: str) -> None:
        self.texts.append(text)
        self.started.set()
        self._finish.wait(2)

    def stop(self) -> None:
        self.stops += 1
        self._finish.set()


def speech(recorder: FakeRecorder, vad: FakeVad) -> None:
    vad.next(True)
    recorder.push(np.full(512, 0.5, dtype=np.float32))
    vad.next(False, [np.full(8_000, 0.5, dtype=np.float32)])
    recorder.push(np.zeros(512, dtype=np.float32))


def test_speech_to_streamed_text_event_order() -> None:
    backend = FakeBackend(answer=("Settings", " is open."))
    recorder = FakeRecorder()
    vad = FakeVad()
    session = DuplexSession(
        backend=backend,
        recorder=recorder,
        vad=vad,
        stt=FakeSTT("What is open?"),
        reply_voice=False,
    )
    log = EventLog(session)
    session.start()
    try:
        speech(recorder, vad)
        assert wait_for(lambda: bool(log.of("response.done")))
        ordered = [
            event.type
            for event in log.events
            if event.type
            in {
                "input_audio.speech_started",
                "input_audio.speech_stopped",
                "transcript.final",
                "response.created",
                "response.text.delta",
                "response.text.done",
                "response.done",
            }
        ]
        assert ordered == [
            "input_audio.speech_started",
            "input_audio.speech_stopped",
            "transcript.final",
            "response.created",
            "response.text.delta",
            "response.text.delta",
            "response.text.done",
            "response.done",
        ]
        assert log.of("response.text.done")[0].data["text"] == "Settings is open."
    finally:
        session.stop()
        log.close()


def test_partial_transcript_is_emitted_while_speech_is_active() -> None:
    recorder = FakeRecorder()
    vad = FakeVad()
    session = DuplexSession(
        backend=FakeBackend(),
        recorder=recorder,
        vad=vad,
        stt=FakeSTT("What is", "What is open?"),
        reply_voice=False,
        partial_transcripts=True,
        partial_interval=0,
    )
    log = EventLog(session)
    session.start()
    try:
        vad.next(True)
        recorder.push(np.full(512, 0.5, dtype=np.float32))
        assert wait_for(lambda: bool(log.of("transcript.partial")))
        vad.next(False, [np.full(8_000, 0.5, dtype=np.float32)])
        recorder.push(np.zeros(512, dtype=np.float32))
        assert wait_for(lambda: bool(log.of("transcript.final")))
        assert log.of("transcript.partial")[0].data["text"] == "What is"
        assert log.of("transcript.final")[0].data["text"] == "What is open?"
    finally:
        session.stop()
        log.close()


def test_push_to_talk_only_listens_between_press_and_release() -> None:
    recorder = FakeRecorder()
    session = DuplexSession(
        backend=FakeBackend(),
        recorder=recorder,
        stt=FakeSTT("What is open?"),
        listen_mode="push_to_talk",
        reply_voice=False,
    )
    log = EventLog(session)
    session.start()
    try:
        assert wait_for(lambda: bool(log.of("session.state")))
        assert log.of("session.state")[-1].data["listening"] is False
        session.press()
        assert wait_for(lambda: log.of("session.state")[-1].data["listening"] is True)
        recorder.push(np.full(8_000, 0.5, dtype=np.float32))
        session.release()
        assert wait_for(lambda: bool(log.of("transcript.final")))
        assert log.of("transcript.final")[0].data["text"] == "What is open?"
        assert log.of("session.state")[-1].data["listening"] is False
    finally:
        session.stop()
        log.close()


def test_typed_clicker_only_request_publishes_commands_and_summary() -> None:
    backend = FakeBackend(route="act")
    session = DuplexSession(backend=backend, listen_mode="off", reply_voice=False)
    log = EventLog(session)
    session.start()
    try:
        session.submit_text("Click Compose")
        assert wait_for(lambda: bool(log.of("response.done")))
        assert log.of("input_text")[0].data["text"] == "Click Compose"
        assert log.of("response.created")[0].data["route"] == "act"
        assert log.of("computer.commands")[0].data["commands"][0]["label"] == "Click Compose"
        assert log.of("pointer.show")[0].data == {"x": 40, "y": 50, "label": "Click Compose"}
        assert log.of("computer.command.results")[0].data["results"] == [
            {"id": "c1", "ok": True}
        ]
        assert log.of("response.text.done")[0].data["text"].endswith("Clicked Compose")
    finally:
        session.stop()
        log.close()


def test_conversation_context_is_kept_across_requests() -> None:
    backend = FakeBackend(answer=("First answer.",))
    session = DuplexSession(backend=backend, listen_mode="off", reply_voice=False)
    log = EventLog(session)
    session.start()
    try:
        session.submit_text("First question")
        assert wait_for(lambda: len(log.of("response.done")) == 1)
        backend.answer_chunks = ("Second answer.",)
        session.submit_text("Follow-up")
        assert wait_for(lambda: len(log.of("response.done")) == 2)
        assert backend.contexts[0] == ()
        assert backend.contexts[1] == (
            {"request": "First question", "response": "First answer.", "route": "answer"},
        )
    finally:
        session.stop()
        log.close()


class FlakyBackend(FakeBackend):
    def __init__(self) -> None:
        super().__init__(answer=("Recovered.",))
        self.calls = 0

    def route(self, text: str, shot: Shot | None = None) -> str:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("request failed")
        return super().route(text, shot)


def test_failed_request_does_not_end_the_session() -> None:
    backend = FlakyBackend()
    session = DuplexSession(backend=backend, listen_mode="off", reply_voice=False)
    log = EventLog(session)
    session.start()
    try:
        session.submit_text("Fail once")
        assert wait_for(
            lambda: any(event.data["status"] == "failed" for event in log.of("response.done"))
        )
        assert log.of("response.text.done")[0].data["text"] == (
            "That request failed. I'm still listening."
        )
        session.submit_text("Try again")
        assert wait_for(
            lambda: any(event.data["status"] == "completed" for event in log.of("response.done"))
        )
        assert [event.data["message"] for event in log.of("error")] == ["request failed"]
    finally:
        session.stop()
        log.close()


def test_barge_in_stops_reply_audio() -> None:
    recorder = FakeRecorder()
    vad = FakeVad()
    tts = FakeTTS(block=True)
    session = DuplexSession(
        backend=FakeBackend(answer=("A long reply.",)),
        recorder=recorder,
        vad=vad,
        stt=FakeSTT("new request"),
        tts=tts,
        reply_voice=True,
        barge_in="always",
    )
    log = EventLog(session)
    session.start()
    try:
        session.submit_text("Tell me more")
        assert wait_for(tts.started.is_set)
        vad.next(True)
        recorder.push(np.full(512, 0.5, dtype=np.float32))
        assert wait_for(lambda: bool(log.of("response.audio.stopped")))
        assert tts.stops == 1
        assert log.of("response.audio.stopped")[0].data["reason"] == "interrupted"
    finally:
        session.stop()
        log.close()


def test_echo_transcript_is_dropped_after_barge_in() -> None:
    recorder = FakeRecorder()
    vad = FakeVad()
    tts = FakeTTS(block=True)
    session = DuplexSession(
        backend=FakeBackend(answer=("Click the blue button.",)),
        recorder=recorder,
        vad=vad,
        stt=FakeSTT("Click the blue button"),
        tts=tts,
        reply_voice=True,
        barge_in="always",
    )
    log = EventLog(session)
    session.start()
    try:
        session.submit_text("Help")
        assert wait_for(tts.started.is_set)
        speech(recorder, vad)
        assert wait_for(lambda: bool(log.of("input_audio.speech_stopped")))
        time.sleep(0.05)
        assert log.of("transcript.final") == []
        assert len(log.of("response.created")) == 1
    finally:
        session.stop()
        log.close()


def test_stop_word_cancels_the_active_task() -> None:
    backend = FakeBackend(route="act", block_run=True)
    recorder = FakeRecorder()
    vad = FakeVad()
    session = DuplexSession(
        backend=backend,
        recorder=recorder,
        vad=vad,
        stt=FakeSTT("stop"),
        reply_voice=False,
    )
    log = EventLog(session)
    session.start()
    try:
        session.submit_text("Open the browser")
        assert backend.run_started.wait(1)
        speech(recorder, vad)
        assert wait_for(
            lambda: any(event.data["status"] == "cancelled" for event in log.of("response.done"))
        )
        assert backend.cancelled.is_set()
        assert len(log.of("response.created")) == 1
        time.sleep(0.05)
        assert log.of("computer.commands") == []
    finally:
        session.stop()
        log.close()


def test_correction_cancels_and_restarts_with_previous_context() -> None:
    backend = FakeBackend(route="act", block_run=True)
    recorder = FakeRecorder()
    vad = FakeVad()
    session = DuplexSession(
        backend=backend,
        recorder=recorder,
        vad=vad,
        stt=FakeSTT("Actually, open the editor"),
        reply_voice=False,
    )
    log = EventLog(session)
    session.start()
    try:
        session.submit_text("Open the browser")
        assert backend.run_started.wait(1)
        speech(recorder, vad)
        assert wait_for(lambda: len(backend.requests) == 2)
        assert backend.requests[1] == (
            "Previous request: Open the browser; correction: Actually, open the editor"
        )
    finally:
        session.stop()
        log.close()


class ChangingScreen:
    def __init__(self) -> None:
        self.captures = 0

    def capture(self, monitor: int | None = None) -> Shot:
        self.captures += 1
        color = "white" if self.captures == 1 else "black"
        return Shot(Image.new("RGB", (32, 32), color), 1, (0, 0), 1.0)


def test_screen_sampler_returns_latest_frame_and_tracks_change() -> None:
    screen = ChangingScreen()
    sampler = ScreenSampler(screen, interval=0.01, idle_timeout=1)
    sampler.touch()
    sampler.start()
    try:
        assert wait_for(lambda: sampler.changed)
        assert sampler.capture().image.getpixel((0, 0)) == (0, 0, 0)
    finally:
        sampler.stop()


def test_screen_sampler_never_exceeds_its_capture_rate_when_touched() -> None:
    screen = ChangingScreen()
    sampler = ScreenSampler(screen, interval=0.05, idle_timeout=1)
    touching = threading.Event()

    def touch_repeatedly() -> None:
        while not touching.wait(0.005):
            sampler.touch()

    sampler.start()
    thread = threading.Thread(target=touch_repeatedly, daemon=True)
    thread.start()
    try:
        time.sleep(0.12)
    finally:
        touching.set()
        thread.join(1)
        sampler.stop()

    assert screen.captures <= 3


def test_screen_sampler_stays_paused_until_activity() -> None:
    screen = ChangingScreen()
    sampler = ScreenSampler(screen, interval=0.01, idle_timeout=0.02)
    sampler.start()
    try:
        time.sleep(0.04)
        assert screen.captures == 0
        sampler.set_task_active(True)
        assert wait_for(lambda: screen.captures > 0)
    finally:
        sampler.stop()
