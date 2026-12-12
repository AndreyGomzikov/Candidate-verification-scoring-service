from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from telegram.error import BadRequest, Forbidden, NetworkError, RetryAfter, TelegramError, TimedOut

from app import texts
from app.config import Settings
from app.handlers import GatekeeperHandlers
from app.models import Candidate, CandidateStatus
from app.scoring import ScoreResult, with_spam_verification
from app.spam_review import SpamVerification


def settings() -> Settings:
    return Settings(
        bot_token="test",
        target_chat_id=-1001,
        admin_chat_id=-2002,
        admin_user_ids={42},
        database_url="sqlite+aiosqlite:///:memory:",
        llm_base_url="https://example.invalid/v1",
        llm_api_key="test",
        llm_model="test",
        llm_timeout_seconds=1,
        auto_reject_spam_score=85,
        auto_reject_core_score_max=15,
        auto_reject_min_ai_confidence=80,
        max_answer_length=2500,
    )


def candidate(**overrides) -> Candidate:
    values = dict(
        id=1,
        user_id=111,
        user_chat_id=777,
        target_chat_id=-1001,
        username="candidate",
        first_name="Test",
        status=CandidateStatus.INTERVIEW.value,
        stage=1,
        location_answer="Батуми",
        business_answer="Основатель IT-компании",
        goal_answer="Нетворкинг и партнёрства",
    )
    values.update(overrides)
    return Candidate(**values)


def score(**overrides) -> ScoreResult:
    values = dict(
        location_score=90,
        business_score=90,
        intent_score=80,
        spam_score=5,
        ai_confidence=95,
        confidence_score=85,
        summary="Подходящий кандидат.",
        risk_flags=[],
    )
    values.update(overrides)
    return ScoreResult(**values)


class NoopScorer:
    async def score(self, **kwargs):
        return score(), "{}"


class RoutingDB:
    def __init__(self, item: Candidate):
        self.item = item
        self.statuses: list[CandidateStatus] = []

    async def save_score(self, candidate_id, score_result, raw):
        return self.item

    async def get_candidate(self, candidate_id):
        return self.item

    async def set_status(self, candidate_id, status, **kwargs):
        self.statuses.append(status)
        self.item.status = status.value
        return self.item


class RejectFailBot:
    def __init__(self):
        self.sent: list[tuple[int, str]] = []

    async def decline_chat_join_request(self, **kwargs):
        raise TelegramError("temporary failure")

    async def send_message(self, chat_id, text, **kwargs):
        self.sent.append((chat_id, text))
        return SimpleNamespace(message_id=1)


class SpamScorer:
    async def score(self, **kwargs):
        result = score(spam_score=99, ai_confidence=99, confidence_score=20)
        return result, "{}"

    async def confirm_high_spam(self, *, score, raw, **kwargs):
        return with_spam_verification(
            score, raw, SpamVerification("confirmed", "Явное массовое навязывание рекламы")
        )


def test_admin_card_stays_under_telegram_limit_with_hostile_html():
    item = candidate(
        first_name="<" * 255,
        username="&" * 255,
        location_answer="<" * 2500,
        business_answer="&" * 2500,
        goal_answer='"' * 2500,
    )
    result = score(
        summary="<" * 1000,
        risk_flags=["&" * 180 for _ in range(8)],
    )
    handler = GatekeeperHandlers(settings=settings(), db=object(), scorer=NoopScorer())
    card = handler._build_admin_card(
        item,
        score=result,
        status_note="<" * 500,
    )
    assert len(card) <= 3900
    assert "&lt;" in card


def test_candidate_notifications_use_user_chat_id_not_user_id():
    item = candidate(user_id=111, user_chat_id=999999)
    bot = RejectFailBot()
    handler = GatekeeperHandlers(settings=settings(), db=object(), scorer=NoopScorer())

    asyncio.run(handler._send_candidate_message(bot, item, "hello"))

    assert bot.sent == [(999999, "hello")]


def test_failed_auto_decline_does_not_mark_candidate_rejected():
    item = candidate(status=CandidateStatus.SCORING.value, stage=4)
    db = RoutingDB(item)
    bot = RejectFailBot()
    handler = GatekeeperHandlers(settings=settings(), db=db, scorer=SpamScorer())

    asyncio.run(handler._score_and_route(bot, item))

    assert db.statuses[-1] == CandidateStatus.PENDING_ADMIN
    assert CandidateStatus.AUTO_REJECTED not in db.statuses
    candidate_texts = [text for chat_id, text in bot.sent if chat_id == item.user_chat_id]
    assert texts.REJECTED not in candidate_texts
    # Only the old first-stage evidence is present; absence of a v3 review
    # must go to manual moderation, NOT attempt Telegram decline.
    assert texts.PENDING_ADMIN in candidate_texts


def test_admin_api_failure_keeps_pending_status_and_buttons():
    item = candidate(status=CandidateStatus.PENDING_ADMIN.value, stage=4)
    db = SimpleNamespace(
        get_candidate=AsyncMock(return_value=item),
        set_status=AsyncMock(),
    )
    bot = SimpleNamespace(
        approve_chat_join_request=AsyncMock(side_effect=TelegramError("request gone")),
        decline_chat_join_request=AsyncMock(),
        send_message=AsyncMock(),
    )
    handler = GatekeeperHandlers(settings=settings(), db=db, scorer=NoopScorer())
    query = SimpleNamespace(
        data="candidate:approve:1",
        message=SimpleNamespace(chat=SimpleNamespace(id=-2002)),
        answer=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
    )
    update = SimpleNamespace(
        callback_query=query,
        effective_user=SimpleNamespace(id=42, full_name="Admin"),
    )
    context = SimpleNamespace(bot=bot)

    asyncio.run(handler.on_admin_decision(update, context))

    db.set_status.assert_not_awaited()
    query.edit_message_reply_markup.assert_not_awaited()
    assert query.answer.await_args.kwargs.get("show_alert") is True


def test_initial_dm_failure_is_not_automatic_decline():
    item = candidate()

    class DB:
        def __init__(self):
            self.last_status = None

        async def get_active_candidate_for_chat(self, *args):
            return None

        async def get_latest_candidate_for_chat(self, *args):
            return None

        async def last_cooldown_declined_request_date(self, *args):
            return None

        async def get_recent_rejected_candidate(self, *args):
            return None

        async def create_candidate(self, **kwargs):
            return item

        async def set_status(self, candidate_id, status, **kwargs):
            self.last_status = status
            item.status = status.value
            return item

    db = DB()

    class Bot:
        def __init__(self):
            self.decline_calls = 0
            self.admin_messages = []

        async def send_message(self, chat_id, text, **kwargs):
            if chat_id == item.user_chat_id:
                raise TelegramError("temporary send failure")
            self.admin_messages.append((chat_id, text))

        async def decline_chat_join_request(self, **kwargs):
            self.decline_calls += 1

    bot = Bot()
    req = SimpleNamespace(
        chat=SimpleNamespace(id=-1001),
        user_chat_id=item.user_chat_id,
        from_user=SimpleNamespace(
            id=item.user_id, username=item.username, first_name=item.first_name
        ),
    )
    update = SimpleNamespace(chat_join_request=req)
    context = SimpleNamespace(bot=bot)
    handler = GatekeeperHandlers(settings=settings(), db=db, scorer=NoopScorer())

    asyncio.run(handler.on_join_request(update, context))

    assert bot.decline_calls == 0
    assert db.last_status == CandidateStatus.PENDING_ADMIN
    assert bot.admin_messages


def test_approval_notifies_candidate_with_exact_link():
    item = candidate(status=CandidateStatus.PENDING_ADMIN.value, stage=4)
    db = SimpleNamespace(
        get_candidate=AsyncMock(return_value=item),
        transition_status_if=AsyncMock(return_value=item),
    )
    bot = SimpleNamespace(
        approve_chat_join_request=AsyncMock(),
        decline_chat_join_request=AsyncMock(),
        send_message=AsyncMock(),
    )
    handler = GatekeeperHandlers(settings=settings(), db=db, scorer=NoopScorer())
    query = SimpleNamespace(
        data="candidate:approve:1",
        message=SimpleNamespace(chat=SimpleNamespace(id=-2002)),
        answer=AsyncMock(),
        edit_message_reply_markup=AsyncMock(),
    )
    update = SimpleNamespace(
        callback_query=query,
        effective_user=SimpleNamespace(id=42, full_name="Admin"),
    )

    asyncio.run(handler.on_admin_decision(update, SimpleNamespace(bot=bot)))

    bot.approve_chat_join_request.assert_awaited_once_with(
        chat_id=item.target_chat_id, user_id=item.user_id
    )
    assert any(
        call.args == (item.user_chat_id, texts.APPROVED)
        for call in bot.send_message.await_args_list
    )
    db.transition_status_if.assert_awaited_once()


# Moderation card delivery: replay only a request known not to have been sent.
# Build the same exception chain as python-telegram-bot's HTTPXRequest.
def _wrapped_network_error(outer, inner):
    outer.__cause__ = inner
    return outer


def _connect_error():
    return _wrapped_network_error(NetworkError("httpx.ConnectError:"), httpx.ConnectError("TLS failed"))


def _card_delivery(monkeypatch, outcomes):
    handler = GatekeeperHandlers(settings=settings(), db=object(), scorer=NoopScorer())
    bot = SimpleNamespace(send_message=AsyncMock(side_effect=outcomes))
    sleep = AsyncMock()
    monkeypatch.setattr("app.handlers.asyncio.sleep", sleep)
    return handler, bot, sleep


@pytest.mark.parametrize("error", [
    _connect_error(),
    _wrapped_network_error(TimedOut(), httpx.ConnectTimeout("connect timed out")),
    _wrapped_network_error(TimedOut(), httpx.PoolTimeout("no connection available")),
])
def test_admin_card_retries_pre_send_error_with_full_payload(monkeypatch, caplog, error):
    h, bot, sleep = _card_delivery(monkeypatch, [error, SimpleNamespace(message_id=7)])
    with caplog.at_level("INFO", logger="app.handlers"):
        asyncio.run(h._send_admin_card(bot, candidate(), score=score()))
    first, second = bot.send_message.await_args_list
    assert first.kwargs == second.kwargs
    assert first.kwargs["parse_mode"] == "HTML"
    assert "Батуми" in first.kwargs["text"]
    assert first.kwargs["reply_markup"] is not None
    sleep.assert_awaited_once_with(1.0)
    assert "admin_card_delivered candidate=1 kind=full attempt=2" in caplog.text


def test_admin_card_retries_twice_then_delivers_full(monkeypatch):
    h, bot, sleep = _card_delivery(monkeypatch, [_connect_error(), _connect_error(), None])
    asyncio.run(h._send_admin_card(bot, candidate(), score=score(), with_buttons=False))
    assert bot.send_message.await_count == 3
    assert all(c.kwargs == bot.send_message.await_args_list[0].kwargs
               for c in bot.send_message.await_args_list)
    assert bot.send_message.await_args.kwargs["reply_markup"] is None
    assert [c.args for c in sleep.await_args_list] == [(1.0,), (2.0,)]


def test_admin_card_fallback_only_after_three_safe_connection_failures(monkeypatch):
    h, bot, sleep = _card_delivery(monkeypatch, [_connect_error() for _ in range(3)] + [None])
    asyncio.run(h._send_admin_card(bot, candidate(), score=score()))
    calls = bot.send_message.await_args_list
    assert len(calls) == 4
    assert all(c.kwargs["parse_mode"] == "HTML" for c in calls[:3])
    assert "parse_mode" not in calls[3].kwargs
    assert "Подробная карточка не отправилась" in calls[3].kwargs["text"]
    assert calls[3].kwargs["reply_markup"] is calls[0].kwargs["reply_markup"]
    assert [c.args for c in sleep.await_args_list] == [(1.0,), (2.0,)]


def test_admin_card_format_rejection_uses_plain_text_without_repeating_html(monkeypatch):
    h, bot, sleep = _card_delivery(monkeypatch, [BadRequest("Can't parse entities"), None])
    asyncio.run(h._send_admin_card(bot, candidate(), score=score()))
    assert bot.send_message.await_count == 2
    assert "parse_mode" not in bot.send_message.await_args.kwargs
    sleep.assert_not_awaited()


@pytest.mark.parametrize("error", [
    TimedOut(),
    _wrapped_network_error(TimedOut(), httpx.ReadTimeout("response lost")),
    _wrapped_network_error(TimedOut(), httpx.WriteTimeout("partial send")),
    _wrapped_network_error(NetworkError("reset"), httpx.ReadError("connection reset")),
    NetworkError("httpx.ConnectError: no reliable cause"),
    Forbidden("bot was kicked"),
    BadRequest("Chat not found"),
    TelegramError("unknown"),
])
def test_admin_card_uncertain_or_permanent_failure_never_resends_or_falls_back(monkeypatch, error):
    h, bot, sleep = _card_delivery(monkeypatch, [error])
    with pytest.raises(type(error)) as raised:
        asyncio.run(h._send_admin_card(bot, candidate(), score=score()))
    assert raised.value is error
    assert bot.send_message.await_count == 1
    sleep.assert_not_awaited()


def test_admin_card_retry_after_waits_before_repeating_same_payload(monkeypatch):
    h, bot, sleep = _card_delivery(monkeypatch, [RetryAfter(3), None])
    asyncio.run(h._send_admin_card(bot, candidate(), score=score()))
    assert bot.send_message.await_count == 2
    assert bot.send_message.await_args_list[0].kwargs == bot.send_message.await_args_list[1].kwargs
    sleep.assert_awaited_once_with(3.0)


def test_admin_card_long_retry_after_never_bypasses_rate_limit(monkeypatch):
    h, bot, sleep = _card_delivery(monkeypatch, [RetryAfter(60)])
    with pytest.raises(RetryAfter):
        asyncio.run(h._send_admin_card(bot, candidate(), score=score()))
    assert bot.send_message.await_count == 1
    sleep.assert_not_awaited()


def test_admin_card_exhausted_retry_after_does_not_send_fallback(monkeypatch):
    h, bot, sleep = _card_delivery(monkeypatch, [RetryAfter(2), RetryAfter(3), RetryAfter(4)])
    with pytest.raises(RetryAfter):
        asyncio.run(h._send_admin_card(bot, candidate(), score=score()))
    assert bot.send_message.await_count == 3
    assert [c.args for c in sleep.await_args_list] == [(2.0,), (3.0,)]


def test_admin_card_safe_retry_then_uncertain_error_does_not_send_fallback(monkeypatch):
    h, bot, sleep = _card_delivery(monkeypatch, [_connect_error(), TimedOut()])
    with pytest.raises(TimedOut):
        asyncio.run(h._send_admin_card(bot, candidate(), score=score()))
    assert bot.send_message.await_count == 2
    sleep.assert_awaited_once_with(1.0)


def test_admin_card_plain_text_fallback_also_retries_safe_connect_error(monkeypatch):
    h, bot, sleep = _card_delivery(monkeypatch, [BadRequest("Message is too long"), _connect_error(), None])
    asyncio.run(h._send_admin_card(bot, candidate(), score=score()))
    assert bot.send_message.await_count == 3
    assert bot.send_message.await_args_list[1].kwargs == bot.send_message.await_args_list[2].kwargs
    sleep.assert_awaited_once_with(1.0)


def test_admin_card_plain_text_fallback_uncertain_result_is_not_repeated(monkeypatch):
    h, bot, sleep = _card_delivery(monkeypatch, [BadRequest("Can't parse entities"), TimedOut()])
    with pytest.raises(TimedOut):
        asyncio.run(h._send_admin_card(bot, candidate(), score=score()))
    assert bot.send_message.await_count == 2
    sleep.assert_not_awaited()
