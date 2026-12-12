"""Test-only compatibility stubs when python-telegram-bot is unavailable.

Production installs the real dependency from requirements.txt. The execution
sandbox used for repository checks may be offline, so these minimal stubs let
unit tests exercise our own routing logic without pretending to test Telegram.
"""
from __future__ import annotations

import sys
import types

try:
    import telegram  # noqa: F401
except ModuleNotFoundError:
    telegram = types.ModuleType("telegram")
    constants = types.ModuleType("telegram.constants")
    errors = types.ModuleType("telegram.error")
    ext = types.ModuleType("telegram.ext")

    class TelegramError(Exception):
        pass

    class NetworkError(TelegramError):
        pass

    class BadRequest(NetworkError):
        pass

    class TimedOut(NetworkError):
        pass

    class Forbidden(TelegramError):
        pass

    class RetryAfter(TelegramError):
        def __init__(self, retry_after):
            self.retry_after = retry_after
            super().__init__(f"Flood control exceeded: {retry_after}")

    class Bot:
        pass

    class Update:
        pass

    class InlineKeyboardButton:
        def __init__(self, text: str, callback_data: str | None = None,
                     url: str | None = None):
            self.text = text
            self.callback_data = callback_data
            self.url = url

    class InputFile:
        def __init__(self, obj, filename=None):
            self.filename = filename
            self.input_file_content = obj.read() if hasattr(obj, "read") else obj

    class ForceReply:
        def __init__(self, selective: bool = False,
                     input_field_placeholder: str | None = None):
            self.selective = selective
            self.input_field_placeholder = input_field_placeholder

    class InlineKeyboardMarkup:
        def __init__(self, inline_keyboard):
            self.inline_keyboard = inline_keyboard

    class ChatMemberStatus:
        OWNER = "creator"  # Telegram API string; python-telegram-bot ChatMemberStatus.OWNER
        ADMINISTRATOR = "administrator"

    class ChatType:
        PRIVATE = "private"

    class ParseMode:
        HTML = "HTML"

    class ContextTypes:
        DEFAULT_TYPE = object

    telegram.InputFile = InputFile
    telegram.Bot = Bot
    telegram.Update = Update
    telegram.InlineKeyboardButton = InlineKeyboardButton
    telegram.InlineKeyboardMarkup = InlineKeyboardMarkup
    telegram.ForceReply = ForceReply
    constants.ChatMemberStatus = ChatMemberStatus
    constants.ChatType = ChatType
    constants.ParseMode = ParseMode
    errors.TelegramError = TelegramError
    errors.NetworkError = NetworkError
    errors.BadRequest = BadRequest
    errors.TimedOut = TimedOut
    errors.Forbidden = Forbidden
    errors.RetryAfter = RetryAfter
    ext.ContextTypes = ContextTypes

    sys.modules["telegram"] = telegram
    sys.modules["telegram.constants"] = constants
    sys.modules["telegram.error"] = errors
    sys.modules["telegram.ext"] = ext
