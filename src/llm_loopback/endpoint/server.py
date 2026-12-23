"""Local HTTP server that emulates the OpenAI, Anthropic and Gemini APIs.

Every request is authenticated with a per-run token, normalized to a
`contracts.LLMRequest`, answered by an `LLMResponder` and formatted in the provider's shape.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import logging
import re
import secrets
import socket
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Final, Self
from urllib.parse import parse_qs, urlsplit

from llm_loopback.contracts import (
    JSONValue,
    LLMRequest,
    LLMResponder,
    Provider,
    RelayError,
    new_request_id,
)

from . import anthropic_api, gemini_api, openai_api
from ._common import ApiFormat, RequestError, dump_json

__all__ = ["LoopbackServer"]

logger = logging.getLogger(__name__)

DEFAULT_MAX_BODY_BYTES: Final = 16 * 1024 * 1024
KEEPALIVE_SECONDS: Final = 10.0
"""Seconds a streaming request waits for the responder before it sends `: keep-alive`."""
_SOCKET_TIMEOUT_SECONDS: Final = 120.0
"""Idle limit for reading a request line and headers on a connection."""
BODY_READ_TIMEOUT_SECONDS: Final = 30.0
"""Limit for each blocking read of a request body; a stalled body gets a 408."""
_SHUTDOWN_JOIN_SECONDS: Final = 5.0
_POLL_INTERVAL_SECONDS: Final = 0.05
"""How often the accept loop checks for shutdown; keeps `close` fast."""
_TOKEN_BYTES: Final = 32
_LOOPBACK_HOST: Final = "127.0.0.1"
_BEARER_PREFIX: Final = "bearer "
_KEY_HEADERS: Final = ("x-api-key", "x-goog-api-key")
_KEY_QUERY_PARAM: Final = "key"
_REDACTED: Final = "***"
_JSON_TYPE: Final = "application/json"
_SSE_TYPE: Final = "text/event-stream"
_KEEPALIVE_FRAME: Final = b": keep-alive\n\n"
_INTERNAL_MESSAGE: Final = "The server failed to answer the request."
_UNAUTHORIZED_MESSAGE: Final = "Invalid or missing API key."

_CHUNK_SIZE: Final = re.compile(rb"[0-9A-Fa-f]+")
_GEMINI_PATH: Final = re.compile(
    r"^/(?:v1beta|v1)/models/(?P<model>[^/:]+):(?P<method>generateContent|streamGenerateContent)$"
)
_CHAT_PATH: Final = "/v1/chat/completions"
_RESPONSES_PATH: Final = "/v1/responses"
_MODELS_PATH: Final = "/v1/models"
_MESSAGES_PATH: Final = "/v1/messages"
_GEMINI_STREAM_METHOD: Final = "streamGenerateContent"
_GEMINI_SSE_ALT: Final = "sse"

_ErrorBody = Callable[[int, str], JSONValue]
_ERROR_BODIES: Final[Mapping[Provider, _ErrorBody]] = {
    Provider.OPENAI: openai_api.error_body,
    Provider.ANTHROPIC: anthropic_api.error_body,
    Provider.GEMINI: gemini_api.error_body,
}


@dataclass(frozen=True, slots=True)
class _Route:
    """A matched endpoint: the provider, its format, and the HTTP method it accepts."""

    provider: Provider
    method: str
    fmt: ApiFormat | None
    """None for the model list, which has no request body."""


class _BodyError(Exception):
    """The request body could not be read; carries the HTTP status to answer with."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _provider_for_path(path: str) -> Provider:
    """Guess which provider's error format suits an unmatched or unauthenticated path."""
    if path.startswith(("/v1beta/", "/v1/models/")) and ":" in path:
        return Provider.GEMINI
    if path.startswith("/v1beta"):
        return Provider.GEMINI
    if path.startswith(_MESSAGES_PATH):
        return Provider.ANTHROPIC
    return Provider.OPENAI


def _match_route(path: str, query: Mapping[str, list[str]]) -> _Route | None:
    gemini = _GEMINI_PATH.match(path)
    if gemini is not None:
        streaming = gemini["method"] == _GEMINI_STREAM_METHOD
        sse = streaming and _GEMINI_SSE_ALT in query.get("alt", [])
        fmt = gemini_api.GeminiFormat(gemini["model"], streaming=streaming, sse=sse)
        return _Route(Provider.GEMINI, "POST", fmt)
    if path == _CHAT_PATH:
        return _Route(Provider.OPENAI, "POST", openai_api.ChatCompletionsFormat())
    if path == _RESPONSES_PATH:
        return _Route(Provider.OPENAI, "POST", openai_api.ResponsesFormat())
    if path == _MESSAGES_PATH:
        return _Route(Provider.ANTHROPIC, "POST", anthropic_api.MessagesFormat())
    if path == _MODELS_PATH:
        return _Route(Provider.OPENAI, "GET", None)
    return None


def _reject_constant(name: str) -> JSONValue:
    raise ValueError(f"invalid JSON constant {name}")


class _Outcome:
    """The result of a responder call that ran on a worker thread."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.text: str | None = None
        self.error: Exception | None = None


class _HTTPServer(ThreadingHTTPServer):
    """`ThreadingHTTPServer` that carries the loopback state for its handlers."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], owner: LoopbackServer) -> None:
        super().__init__(address, _Handler)
        self.owner = owner
        self._connections: set[socket.socket] = set()
        self._connections_lock = threading.Lock()
        self._closing = False

    def track(self, connection: socket.socket) -> None:
        """Remember an open client connection so `close_connections` can end it."""
        with self._connections_lock:
            if not self._closing:
                self._connections.add(connection)
                return
        # Accepted just before the server closed: end it now instead of serving it.
        _shutdown_socket(connection)

    def untrack(self, connection: socket.socket) -> None:
        """Forget a client connection whose handler has finished."""
        with self._connections_lock:
            self._connections.discard(connection)

    def close_connections(self) -> None:
        """End every open client connection, so idle keep-alive handlers stop waiting."""
        with self._connections_lock:
            self._closing = True
            connections = list(self._connections)
            self._connections.clear()
        for connection in connections:
            _shutdown_socket(connection)

    def handle_error(self, request: object, client_address: object) -> None:
        """Log connection-level failures without a traceback or request details."""
        logger.debug("connection handler failed")


class _Handler(BaseHTTPRequestHandler):
    """Serves one connection; HTTP/1.1 keep-alive is used for JSON replies."""

    protocol_version = "HTTP/1.1"
    timeout = _SOCKET_TIMEOUT_SECONDS
    server: _HTTPServer
    _body_read = False
    _headers_sent = False

    def setup(self) -> None:
        """Start serving a connection and register it with the server."""
        super().setup()
        self.server.track(self.connection)

    def finish(self) -> None:
        """Unregister the connection, then flush and close it."""
        self.server.untrack(self.connection)
        super().finish()

    def log_message(self, format: str, *args: object) -> None:
        """Drop access logging: request lines can carry the token in a query string."""

    # Every method goes through one dispatcher so that unknown ones get a provider error.
    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_PUT(self) -> None:
        self._handle("PUT")

    def do_PATCH(self) -> None:
        self._handle("PATCH")

    def do_DELETE(self) -> None:
        self._handle("DELETE")

    def do_OPTIONS(self) -> None:
        self._handle("OPTIONS")

    def do_HEAD(self) -> None:
        self._handle("HEAD")

    # --- dispatch --------------------------------------------------------------------------

    def _handle(self, method: str) -> None:
        self._body_read = False
        self._headers_sent = False
        parts = urlsplit(self.path)
        query = parse_qs(parts.query)
        try:
            self._dispatch(method, parts.path, query)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
        except Exception as exc:  # noqa: BLE001 - HTTP boundary: convert to a 500
            logger.error("request handler failed: %s", type(exc).__name__)
            self.close_connection = True
            if not self._headers_sent:
                self._send_error(_provider_for_path(parts.path), 500, _INTERNAL_MESSAGE)

    def _dispatch(self, method: str, path: str, query: Mapping[str, list[str]]) -> None:
        provider = _provider_for_path(path)
        if not self._authorized(query):
            self._send_error(provider, HTTPStatus.UNAUTHORIZED, _UNAUTHORIZED_MESSAGE)
            return
        route = _match_route(path, query)
        if route is None:
            self._send_error(provider, HTTPStatus.NOT_FOUND, f"Unknown path: {path}")
            return
        if method != route.method:
            self._send_error(
                route.provider,
                HTTPStatus.METHOD_NOT_ALLOWED,
                f"Method {method} is not allowed for {path}.",
                allow=route.method,
            )
            return
        if route.fmt is None:
            self._send_json(HTTPStatus.OK, openai_api.models_body())
            return
        self._serve_generation(route.fmt)

    def _authorized(self, query: Mapping[str, list[str]]) -> bool:
        candidates: list[str] = []
        authorization = self.headers.get("Authorization", "")
        if authorization.lower().startswith(_BEARER_PREFIX):
            candidates.append(authorization[len(_BEARER_PREFIX) :].strip())
        for name in _KEY_HEADERS:
            value = self.headers.get(name)
            if value:
                candidates.append(value.strip())
        candidates.extend(query.get(_KEY_QUERY_PARAM, []))
        expected = self.server.owner.token.encode()
        matched = False
        for candidate in candidates:  # compare every candidate: no early exit
            matched = hmac.compare_digest(candidate.encode(), expected) or matched
        return matched

    # --- generation ------------------------------------------------------------------------

    def _serve_generation(self, fmt: ApiFormat) -> None:
        provider = _provider_for_fmt(fmt)
        try:
            body = self._read_json_body()
        except _BodyError as exc:
            self._send_error(provider, exc.status, str(exc))
            return
        try:
            request = fmt.normalize(body, new_request_id())
        except RequestError as exc:
            self._send_error(provider, HTTPStatus.BAD_REQUEST, str(exc))
            return
        logger.debug(
            "relaying %s request %s (model=%s, stream=%s)",
            request.provider.value,
            request.request_id,
            request.model,
            request.stream,
        )
        if request.stream and fmt.sse:
            self._serve_sse(fmt, request)
            return
        try:
            text = self._answer(request)
        except RelayError as exc:
            self._send_error(provider, HTTPStatus.BAD_GATEWAY, str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - responder boundary: convert to a 500
            logger.error("responder failed: %s", type(exc).__name__)
            self._send_error(provider, HTTPStatus.INTERNAL_SERVER_ERROR, _INTERNAL_MESSAGE)
            return
        self._send_json(HTTPStatus.OK, fmt.reply(request, text))

    def _answer(self, request: LLMRequest) -> str:
        responder: LLMResponder = self.server.owner.responder
        return responder(request)

    def _serve_sse(self, fmt: ApiFormat, request: LLMRequest) -> None:
        provider = request.provider
        outcome = _Outcome()

        def work() -> None:
            try:
                outcome.text = self._answer(request)
            except Exception as exc:  # noqa: BLE001 - responder boundary: handed to the request thread
                outcome.error = exc
            finally:
                outcome.done.set()

        threading.Thread(target=work, name="loopback-responder", daemon=True).start()
        started = False
        if fmt.early_stream:
            while not outcome.done.wait(timeout=KEEPALIVE_SECONDS):
                if not started:
                    self._begin_stream()
                    started = True
                self._write(_KEEPALIVE_FRAME)
        else:
            # This SDK cannot take comment lines or in-stream errors: reply only when done.
            outcome.done.wait()
        error = outcome.error
        if error is not None:
            if isinstance(error, RelayError):
                status, message = HTTPStatus.BAD_GATEWAY, str(error)
            else:
                logger.error("responder failed: %s", type(error).__name__)
                status, message = HTTPStatus.INTERNAL_SERVER_ERROR, _INTERNAL_MESSAGE
            if started:
                self._write(fmt.error_frame(status, self._scrub(message)))
                self.close_connection = True
            else:
                self._send_error(provider, status, message)
            return
        if not started:
            self._begin_stream()
        for frame in fmt.stream_frames(request, outcome.text or ""):
            self._write(frame)

    def _begin_stream(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", _SSE_TYPE)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self._headers_sent = True
        self.close_connection = True

    def _write(self, data: bytes) -> None:
        self.wfile.write(data)
        self.wfile.flush()

    # --- request body ----------------------------------------------------------------------

    def _read_json_body(self) -> Mapping[str, JSONValue]:
        raw = self._read_body()
        try:
            value = json.loads(raw, parse_constant=_reject_constant)
        except (ValueError, RecursionError) as exc:  # includes JSON and Unicode decode errors
            raise _BodyError(HTTPStatus.BAD_REQUEST, "Request body is not valid JSON.") from exc
        if not isinstance(value, dict):
            raise _BodyError(HTTPStatus.BAD_REQUEST, "Request body must be a JSON object.")
        return value

    def _read_body(self) -> bytes:
        self.connection.settimeout(BODY_READ_TIMEOUT_SECONDS)
        try:
            return self._read_body_bytes()
        except TimeoutError as exc:
            raise _BodyError(
                HTTPStatus.REQUEST_TIMEOUT, "Timed out while reading the request body."
            ) from exc
        finally:
            self.connection.settimeout(self.timeout)

    def _read_body_bytes(self) -> bytes:
        limit = self.server.owner.max_body_bytes
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            data = self._read_chunked(limit)
        else:
            header = self.headers.get("Content-Length")
            try:
                length = int(header) if header is not None else 0
            except ValueError as exc:
                raise _BodyError(HTTPStatus.BAD_REQUEST, "Invalid Content-Length.") from exc
            if length < 0:
                raise _BodyError(HTTPStatus.BAD_REQUEST, "Invalid Content-Length.")
            if length > limit:
                raise _BodyError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, _too_large(limit))
            data = self.rfile.read(length)
            if len(data) != length:
                raise _BodyError(HTTPStatus.BAD_REQUEST, "Request body ended early.")
        self._body_read = True
        return data

    def _read_chunked(self, limit: int) -> bytes:
        chunks: list[bytes] = []
        total = 0
        while True:
            line = self.rfile.readline(65537).split(b";", 1)[0].strip()
            # int() alone also takes signs, `0x` and `_`; a negative size would read it all.
            if not _CHUNK_SIZE.fullmatch(line):
                raise _BodyError(HTTPStatus.BAD_REQUEST, "Invalid chunked encoding.")
            size = int(line, 16)
            if size == 0:
                while self.rfile.readline(65537).strip():  # skip trailers
                    pass
                return b"".join(chunks)
            total += size
            if total > limit:
                raise _BodyError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, _too_large(limit))
            chunk = self.rfile.read(size)
            if len(chunk) != size:
                raise _BodyError(HTTPStatus.BAD_REQUEST, "Request body ended early.")
            chunks.append(chunk)
            self.rfile.readline(3)  # CRLF after each chunk

    # --- responses -------------------------------------------------------------------------

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """Answer stdlib-detected errors (431, 414, ...) with a provider-shaped JSON body."""
        path = urlsplit(getattr(self, "path", "") or "").path
        phrase = message or HTTPStatus(code).phrase
        self.close_connection = True
        self._send_error(_provider_for_path(path), code, phrase)

    def _scrub(self, message: str) -> str:
        token = self.server.owner.token
        return message.replace(token, _REDACTED) if token else message

    def _send_error(
        self, provider: Provider, status: int, message: str, *, allow: str | None = None
    ) -> None:
        body = _ERROR_BODIES[provider](int(status), self._scrub(message))
        self._send_json(status, body, allow=allow)

    def _send_json(self, status: int, payload: JSONValue, *, allow: str | None = None) -> None:
        data = dump_json(payload)
        self.send_response(status)
        self.send_header("Content-Type", _JSON_TYPE)
        self.send_header("Content-Length", str(len(data)))
        if allow is not None:
            self.send_header("Allow", allow)
        if status >= HTTPStatus.BAD_REQUEST and not self._body_read:
            # The unread body would corrupt the next request on a kept-alive connection.
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self._headers_sent = True
        if getattr(self, "command", None) != "HEAD":
            self.wfile.write(data)


def _shutdown_socket(connection: socket.socket) -> None:
    """Shut down both directions of a client socket; a socket already closed is fine."""
    # OSError means the peer or the handler closed it first; nothing is left to end.
    with contextlib.suppress(OSError):
        connection.shutdown(socket.SHUT_RDWR)


def _too_large(limit: int) -> str:
    return f"Request body exceeds the {limit} byte limit."


def _provider_for_fmt(fmt: ApiFormat) -> Provider:
    if isinstance(fmt, gemini_api.GeminiFormat):
        return Provider.GEMINI
    if isinstance(fmt, anthropic_api.MessagesFormat):
        return Provider.ANTHROPIC
    return Provider.OPENAI


class LoopbackServer:
    """A local endpoint that answers provider SDK calls through an `LLMResponder`.

    The server binds to `host` (loopback by default), requires a random per-run token on every
    request and serves each request on its own thread. Use it as a context manager or call
    `start` and `close` explicitly.
    """

    def __init__(
        self,
        responder: LLMResponder,
        *,
        host: str = _LOOPBACK_HOST,
        port: int = 0,
        token: str | None = None,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    ) -> None:
        """Create a server that has not started yet.

        Args:
            responder: Called once per request, on a server thread, to produce the reply text.
            host: Interface to bind.
            port: TCP port, or 0 to let the OS choose one at `start`.
            token: The shared secret; a random 32-byte url-safe token when None.
            max_body_bytes: Largest accepted request body.

        Raises:
            ValueError: `token` is empty, `max_body_bytes` is not positive or `port` is invalid.
        """
        if token is not None and not token:
            raise ValueError("token must not be empty")
        if max_body_bytes <= 0:
            raise ValueError("max_body_bytes must be positive")
        if not 0 <= port <= 65535:
            raise ValueError("port must be between 0 and 65535")
        self.responder = responder
        self.max_body_bytes = max_body_bytes
        self._host = host
        self._requested_port = port
        self._token = token if token is not None else secrets.token_urlsafe(_TOKEN_BYTES)
        self._httpd: _HTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._closed = False

    def start(self) -> None:
        """Bind the socket and serve requests on a daemon thread.

        Raises:
            RuntimeError: The server was already started or has been closed.
            OSError: The address cannot be bound.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("server is closed")
            if self._httpd is not None:
                raise RuntimeError("server is already started")
            httpd = _HTTPServer((self._host, self._requested_port), self)
            thread = threading.Thread(
                target=httpd.serve_forever,
                kwargs={"poll_interval": _POLL_INTERVAL_SECONDS},
                name="llm-loopback-endpoint",
                daemon=True,
            )
            thread.start()
            self._httpd = httpd
            self._thread = thread
        logger.debug("endpoint listening on port %d", self.port)

    def close(self) -> None:
        """Stop serving and release the socket. Safe to call more than once."""
        with self._lock:
            self._closed = True
            httpd, thread = self._httpd, self._thread
            self._httpd = None
            self._thread = None
        if httpd is None:
            return
        httpd.shutdown()
        httpd.server_close()
        httpd.close_connections()
        if thread is not None:
            thread.join(timeout=_SHUTDOWN_JOIN_SECONDS)

    def __enter__(self) -> Self:
        if self._httpd is None and not self._closed:
            self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def port(self) -> int:
        """The bound TCP port.

        Raises:
            RuntimeError: The server was never started and no fixed port was requested.
        """
        httpd = self._httpd
        if httpd is not None:
            return int(httpd.server_address[1])
        if self._requested_port:
            return self._requested_port
        raise RuntimeError("server is not started")

    @property
    def base_url(self) -> str:
        """The server's root URL, such as `http://127.0.0.1:54321`."""
        host = f"[{self._host}]" if ":" in self._host else self._host
        return f"http://{host}:{self.port}"

    @property
    def token(self) -> str:
        """The shared secret that clients must present."""
        return self._token

    def kernel_env(self) -> dict[str, str]:
        """Return the environment variables that point provider SDKs at this server."""
        base = self.base_url
        return {
            "OPENAI_BASE_URL": f"{base}/v1",
            "OPENAI_API_BASE": f"{base}/v1",
            "ANTHROPIC_BASE_URL": base,
            "ANTHROPIC_API_URL": base,
            "GOOGLE_GEMINI_BASE_URL": base,
            "OPENAI_API_KEY": self._token,
            "ANTHROPIC_API_KEY": self._token,
            "GOOGLE_API_KEY": self._token,
        }
