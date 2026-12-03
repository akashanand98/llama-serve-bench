import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("llm-api")

LLAMA_BASE_URL = os.getenv(
    "LLAMA_BASE_URL", "http://127.0.0.1:9931"
).rstrip("/")

LLAMA_MODEL = os.getenv(
    "LLAMA_MODEL", "ggml-org/Qwen3.5-0.8B-GGUF"
)

LLAMA_API_KEY = os.getenv("LLAMA_API_KEY", "")


@asynccontextmanager
async def lifespan(app: FastAPI):
    headers = {}
    if LLAMA_API_KEY:
        headers["Authorization"] = f"Bearer {LLAMA_API_KEY}"

    async with httpx.AsyncClient(
        base_url=LLAMA_BASE_URL,
        headers=headers,
        trust_env=False,
        limits=httpx.Limits(max_connections=8, max_keepalive_connections=8),
        timeout=httpx.Timeout(
            connect=10.0,
            read=300.0,
            write=30.0,
            pool=10.0,
        ),
    ) as client:
        app.state.llama_client = client
        yield


app = FastAPI(
    title="Local LLM API",
    version="1.0.0",
    lifespan=lifespan,
)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=512, ge=1, le=4096)
    stream: bool = True
    seed: int | None = None
    cache_prompt: bool | None = None


@app.post("/chat")
async def chat(body: ChatRequest, request: Request):
    client: httpx.AsyncClient = request.app.state.llama_client

    payload = {
        "model": LLAMA_MODEL,
        "messages": [message.model_dump() for message in body.messages],
        "temperature": body.temperature,
        "max_tokens": body.max_tokens,
        "stream": body.stream,
        "chat_template_kwargs": {
            "enable_thinking": False,
        },
        "stream_options": {
            "include_usage": True,
        },
    }

    if body.seed is not None:
        payload["seed"] = body.seed
    if body.cache_prompt is not None:
        payload["cache_prompt"] = body.cache_prompt

    # Open the upstream response before returning StreamingResponse,
    # so connection failures and HTTP errors get proper HTTP statuses.
    try:
        upstream = await client.send(
            client.build_request(
                "POST",
                "/v1/chat/completions",
                json=payload,
            ),
            stream=True,
        )
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="Timed out connecting to llama.cpp.",
        ) from exc
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Cannot reach llama.cpp at {LLAMA_BASE_URL}.",
        ) from exc

    if upstream.is_error:
        try:
            raw = await upstream.aread()
            detail = raw.decode("utf-8", errors="replace")[:2000]
        finally:
            await upstream.aclose()

        raise HTTPException(
            status_code=upstream.status_code,
            detail=f"llama.cpp error: {detail}",
        )

    if not body.stream:
        try:
            await upstream.aread()
            return upstream.json()
        except httpx.TimeoutException as exc:
            raise HTTPException(
                status_code=504,
                detail="Timed out waiting for generation.",
            ) from exc
        except (httpx.RequestError, ValueError) as exc:
            raise HTTPException(
                status_code=502,
                detail="Invalid or interrupted response from llama.cpp.",
            ) from exc
        finally:
            await upstream.aclose()

    async def stream_events():
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        except httpx.RequestError:
            logger.exception("Upstream generation stream interrupted")

            # HTTP headers have already been sent, so report an
            # interrupted stream as an SSE error event instead.
            error = json.dumps({
                "error": {
                    "message": "The llama.cpp stream was interrupted."
                }
            })
            yield f"\nevent: error\ndata: {error}\n\n".encode("utf-8")
        finally:
            await upstream.aclose()

    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
        background=BackgroundTask(upstream.aclose),
    )