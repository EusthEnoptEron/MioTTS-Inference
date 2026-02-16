from __future__ import annotations

import asyncio
import base64
import io
import logging
import struct
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from .asr import ASRConfig, ASRService
from .audio import load_reference_audio_bytes, load_reference_audio_path, write_wav_bytes
from .best_of_n import BestOfNCandidate, detect_language, score_candidates
from .codec import MioCodecService
from .config import get_audio_config, get_config, get_llm_defaults
from .llm_client import LLMClient
from .schemas import (
    BestOfNConfig,
    LLMParams,
    OutputConfig,
    ReferenceConfig,
    TTSRequest,
    TTSResponse,
    TTSTimings,
)
from .text import normalize_text
from .token_parser import TOKEN_PATTERN, parse_speech_tokens

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = get_config()
    _configure_torch(config)
    llm_client = LLMClient(
        base_url=config.llm_base_url,
        api_key=config.llm_api_key,
        timeout=config.llm_timeout,
    )
    codec_service = MioCodecService(
        model_id=config.codec_model_id,
        device=config.device,
        presets_dir=config.presets_dir,
    )
    codec_service.load()
    asr_service = None
    if config.best_of_n_enabled:
        try:
            asr_config = ASRConfig(
                model_id=config.asr_model,
                device=config.asr_device,
                compute_type=config.asr_compute_type,
                batch_size=config.asr_batch_size,
                language=config.asr_language,
            )
            asr_service = ASRService(asr_config)
            asr_service.load()
        except Exception as exc:
            logger.warning("ASR unavailable: %s", exc)
            asr_service = None
    app.state.llm_client = llm_client
    app.state.codec_service = codec_service
    app.state.asr_service = asr_service

    yield

    await llm_client.close()


app = FastAPI(title="MioTTS API Server", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/presets")
async def list_presets() -> dict[str, Any]:
    codec_service: MioCodecService = app.state.codec_service
    return {"presets": codec_service.list_presets()}


@app.post("/v1/tts")
async def tts_json(request: TTSRequest, client_request: Request):
    output_format = _resolve_output_format(request.output, default_format="base64")
    stream_output = _resolve_stream_output(request.output)
    result = await _run_tts(
        request,
        output_format,
        stream_output=stream_output,
        client_request=client_request,
    )
    return result


@app.get("/v1/tts")
async def tts_get(
    client_request: Request,
    text: str = Query(...),
    reference_preset_id: str | None = Query(None),
    reference_voice_id: str | None = Query(None),
    model: str | None = Query(None),
    temperature: float | None = Query(None),
    top_p: float | None = Query(None),
    max_tokens: int | None = Query(None),
    repetition_penalty: float | None = Query(None),
    presence_penalty: float | None = Query(None),
    frequency_penalty: float | None = Query(None),
    output_format: str | None = Query(None),
    stream: bool | None = Query(None),
    best_of_n_enabled: bool | None = Query(None),
    best_of_n_n: int | None = Query(None),
    best_of_n_language: str | None = Query(None),
):
    if bool(reference_preset_id) == bool(reference_voice_id):
        raise HTTPException(
            status_code=400,
            detail="Provide exactly one of reference_preset_id or reference_voice_id.",
        )

    try:
        best_of_n = None
        if any(
            value is not None
            for value in (
                best_of_n_enabled,
                best_of_n_n,
                best_of_n_language,
            )
        ):
            best_of_n = BestOfNConfig(
                enabled=best_of_n_enabled,
                n=best_of_n_n,
                language=best_of_n_language,
            )

        reference = (
            ReferenceConfig(type="preset", preset_id=reference_preset_id)
            if reference_preset_id
            else ReferenceConfig(type="voice", voice_id=reference_voice_id)
        )
        request = TTSRequest(
            text=text,
            reference=reference,
            llm=LLMParams(
                model=model,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
            ),
            output=OutputConfig(format=output_format, stream=stream),
            best_of_n=best_of_n,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc

    resolved_format = _resolve_output_format(request.output, default_format="wav")
    stream_output = _resolve_stream_output(request.output)
    return await _run_tts(
        request,
        resolved_format,
        stream_output=stream_output,
        client_request=client_request,
    )


@app.post("/v1/tts/file")
async def tts_file(
    client_request: Request,
    text: str = Form(...),
    reference_audio: UploadFile | None = File(None),
    reference_preset_id: str | None = Form(None),
    reference_voice_id: str | None = Form(None),
    model: str | None = Form(None),
    temperature: float | None = Form(None),
    top_p: float | None = Form(None),
    max_tokens: int | None = Form(None),
    repetition_penalty: float | None = Form(None),
    presence_penalty: float | None = Form(None),
    frequency_penalty: float | None = Form(None),
    output_format: str | None = Form(None),
    stream: bool | None = Form(None),
    best_of_n_enabled: bool | None = Form(None),
    best_of_n_n: int | None = Form(None),
    best_of_n_language: str | None = Form(None),
):
    reference_input_count = (
        int(reference_audio is not None)
        + int(bool(reference_preset_id))
        + int(bool(reference_voice_id))
    )
    if reference_input_count != 1:
        raise HTTPException(
            status_code=400,
            detail=(
                "Provide exactly one reference source: reference_audio, "
                "reference_preset_id, or reference_voice_id."
            ),
        )

    reference: ReferenceConfig | None = None
    reference_bytes: bytes | None = None
    if reference_audio is not None:
        reference_bytes = await _read_reference_file(reference_audio)
        reference = ReferenceConfig(type="base64", data="")
    elif reference_preset_id:
        reference = ReferenceConfig(type="preset", preset_id=reference_preset_id)
    elif reference_voice_id:
        reference = ReferenceConfig(type="voice", voice_id=reference_voice_id)

    try:
        best_of_n = None
        if any(
            value is not None
            for value in (
                best_of_n_enabled,
                best_of_n_n,
                best_of_n_language,
            )
        ):
            best_of_n = BestOfNConfig(
                enabled=best_of_n_enabled,
                n=best_of_n_n,
                language=best_of_n_language,
            )

        request = TTSRequest(
            text=text,
            reference=reference,
            llm=LLMParams(
                model=model,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
            ),
            output=OutputConfig(format=output_format, stream=stream),
            best_of_n=best_of_n,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc
    output_format = _resolve_output_format(request.output, default_format="wav")
    stream_output = _resolve_stream_output(request.output)
    return await _run_tts(
        request,
        output_format,
        reference_bytes=reference_bytes,
        stream_output=stream_output,
        client_request=client_request,
    )


async def _run_tts(
    request: TTSRequest,
    output_format: str,
    reference_bytes: bytes | None = None,
    stream_output: bool = False,
    client_request: Request | None = None,
):
    config = get_config()
    llm_defaults = get_llm_defaults()
    codec_service: MioCodecService = app.state.codec_service
    llm_client: LLMClient = app.state.llm_client

    if not request.text:
        raise HTTPException(status_code=400, detail="text is required")
    if len(request.text) > config.max_text_length:
        raise HTTPException(
            status_code=400,
            detail=f"text is too long (max {config.max_text_length} characters)",
        )
    await _ensure_request_connected(client_request)

    detected_language = detect_language(request.text)
    if detected_language == "ja":
        normalized = normalize_text(request.text)
    else:
        normalized = request.text.strip()

    llm_params = request.llm or LLMParams()
    model = llm_params.model or config.llm_model
    temperature = (
        llm_params.temperature if llm_params.temperature is not None else llm_defaults.temperature
    )
    top_p = llm_params.top_p if llm_params.top_p is not None else llm_defaults.top_p
    max_tokens = (
        llm_params.max_tokens if llm_params.max_tokens is not None else llm_defaults.max_tokens
    )
    repetition_penalty = (
        llm_params.repetition_penalty
        if llm_params.repetition_penalty is not None
        else llm_defaults.repetition_penalty
    )
    presence_penalty = (
        llm_params.presence_penalty
        if llm_params.presence_penalty is not None
        else llm_defaults.presence_penalty
    )
    frequency_penalty = (
        llm_params.frequency_penalty
        if llm_params.frequency_penalty is not None
        else llm_defaults.frequency_penalty
    )
    messages: list[dict[str, Any]] = []
    messages.append({"role": "user", "content": normalized})

    best_of_n = _resolve_best_of_n(request, config)
    asr_service: ASRService | None = app.state.asr_service
    logger.debug(
        "Best-of-n resolved: enabled=%s n=%d lang=%s",
        best_of_n.enabled,
        best_of_n.n,
        best_of_n.language,
    )

    if not model:
        try:
            model = await llm_client.resolve_model(model)
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Failed to resolve LLM model: {exc}"
            ) from exc

    if stream_output:
        if output_format != "wav":
            raise HTTPException(
                status_code=400, detail="Streaming output requires output.format='wav'."
            )
        if best_of_n.enabled and best_of_n.n > 1:
            raise HTTPException(
                status_code=400, detail="Streaming output does not support best_of_n > 1."
            )
        return await _run_tts_streaming(
            request=request,
            normalized_text=normalized,
            model=model,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            messages=messages,
            reference_bytes=reference_bytes,
            codec_service=codec_service,
            llm_client=llm_client,
            config=config,
            client_request=client_request,
        )

    t0 = time.perf_counter()
    try:
        llm_texts = await _await_with_disconnect(
            _fetch_llm_candidates(
                llm_client=llm_client,
                messages=messages,
                model=model,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                n=best_of_n.n if best_of_n.enabled else 1,
            ),
            client_request,
        )
    except Exception as exc:
        logger.exception("LLM request failed")
        raise HTTPException(status_code=502, detail=f"LLM request failed: {exc}") from exc
    t1 = time.perf_counter()

    tokens_list: list[list[int]] = []
    for llm_text in llm_texts:
        try:
            tokens_list.append(parse_speech_tokens(llm_text))
        except ValueError as exc:
            logger.warning("Skipping candidate with invalid tokens: %s", exc)
    if not tokens_list:
        raise HTTPException(status_code=422, detail="No speech tokens found in LLM output.")
    logger.debug(
        "LLM candidates: count=%d token_lengths=%s", len(tokens_list), [len(t) for t in tokens_list]
    )
    t2 = time.perf_counter()

    reference_waveform = None
    global_embedding = None
    if request.reference is None:
        raise HTTPException(status_code=400, detail="reference is required")

    if request.reference.type == "base64":
        if reference_bytes is None:
            if not request.reference.data:
                raise HTTPException(status_code=400, detail="reference.data is required")
            try:
                payload = request.reference.data
                if "base64," in payload:
                    payload = payload.split("base64,", 1)[1]
                max_bytes = config.max_reference_mb * 1024 * 1024
                payload = _strip_base64_whitespace(payload)
                estimated_size = _estimate_base64_decoded_size(payload)
                if estimated_size > max_bytes:
                    raise HTTPException(
                        status_code=400,
                        detail=f"reference audio too large (max {config.max_reference_mb} MB)",
                    )
                reference_bytes = base64.b64decode(payload, validate=True)
                if len(reference_bytes) > max_bytes:
                    raise HTTPException(
                        status_code=400,
                        detail=f"reference audio too large (max {config.max_reference_mb} MB)",
                    )
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=400, detail="invalid base64 reference") from exc
        try:
            reference_waveform = load_reference_audio_bytes(reference_bytes, codec_service.sample_rate)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="invalid reference audio") from exc
        reference_waveform = _trim_reference(
            reference_waveform, codec_service.sample_rate, config.max_reference_seconds
        )
    elif request.reference.type == "preset":
        preset_id = request.reference.preset_id
        if not preset_id:
            raise HTTPException(status_code=400, detail="reference.preset_id is required")
        try:
            global_embedding = codec_service.load_preset_embedding(preset_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    elif request.reference.type == "voice":
        voice_id = request.reference.voice_id
        if not voice_id:
            raise HTTPException(status_code=400, detail="reference.voice_id is required")
        voice_path = _resolve_voice_path(voice_id, config.voices_dir)
        try:
            reference_waveform = load_reference_audio_path(str(voice_path), codec_service.sample_rate)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="invalid voice reference audio") from exc
        reference_waveform = _trim_reference(
            reference_waveform, codec_service.sample_rate, config.max_reference_seconds
        )
    else:
        raise HTTPException(status_code=400, detail="unsupported reference.type")

    best_of_n_sec = None
    asr_sec = None

    if best_of_n.enabled and best_of_n.n > 1 and len(tokens_list) > 1:
        if asr_service is None:
            raise HTTPException(status_code=400, detail="ASR is not available on the server")
        await _ensure_request_connected(client_request)
        try:
            audio_batch, audio_lengths = codec_service.synthesize_batch(
                tokens_list,
                reference_waveform,
                global_embedding,
            )
        except Exception as exc:
            logger.exception("Codec synthesis failed")
            raise HTTPException(status_code=500, detail=f"Codec synthesis failed: {exc}") from exc

        t3 = time.perf_counter()

        lengths = (
            audio_lengths.tolist() if hasattr(audio_lengths, "tolist") else list(audio_lengths)
        )
        candidates: list[BestOfNCandidate] = []
        for idx, tokens in enumerate(tokens_list):
            audio_len = int(lengths[idx]) if lengths else audio_batch.shape[1]
            audio = audio_batch[idx, :audio_len]
            candidates.append(BestOfNCandidate(tokens=tokens, audio=audio))
        logger.debug("Decoded batch: audio_lengths=%s", lengths)

        rank_start = time.perf_counter()
        try:
            await _ensure_request_connected(client_request)
            best_idx, asr_sec = await _await_with_disconnect(
                score_candidates(
                    text=normalized,
                    candidates=candidates,
                    sample_rate=codec_service.sample_rate,
                    language=best_of_n.language,
                    asr_service=asr_service,
                ),
                client_request,
            )
        except Exception as exc:
            logger.exception("Best-of-n scoring failed")
            raise HTTPException(status_code=500, detail=f"Best-of-n scoring failed: {exc}") from exc
        rank_end = time.perf_counter()
        total_rank_sec = rank_end - rank_start
        best_of_n_sec = total_rank_sec
        if asr_sec is not None:
            best_of_n_sec = max(0.0, total_rank_sec - asr_sec)

        selected = candidates[best_idx]
        tokens = selected.tokens
        audio = selected.audio
        logger.debug("Best-of-n selected index=%d tokens=%d", best_idx, len(tokens))
    else:
        tokens = tokens_list[0]
        await _ensure_request_connected(client_request)
        try:
            audio = codec_service.synthesize(tokens, reference_waveform, global_embedding)
        except Exception as exc:
            logger.exception("Codec synthesis failed")
            raise HTTPException(status_code=500, detail=f"Codec synthesis failed: {exc}") from exc
        t3 = time.perf_counter()

    codec_sample_rate = codec_service.sample_rate

    t4 = time.perf_counter()

    audio_sec = 0.0
    if codec_sample_rate > 0:
        audio_sec = float(audio.numel()) / float(codec_sample_rate)
    rtf = (t4 - t0) / audio_sec if audio_sec > 0 else 0.0

    timings = TTSTimings(
        llm_sec=round(t1 - t0, 4),
        parse_sec=round(t2 - t1, 4),
        codec_sec=round(t3 - t2, 4),
        total_sec=round(t4 - t0, 4),
        best_of_n_sec=round(best_of_n_sec, 4) if best_of_n_sec is not None else None,
        asr_sec=round(asr_sec, 4) if asr_sec is not None else None,
    )
    uvicorn_logger = logging.getLogger("uvicorn.error")
    uvicorn_logger.info(
        "TTS timings: total=%.3fs llm=%.3fs parse=%.3fs codec=%.3fs best_of_n=%.3fs asr=%.3fs rtf=%.3f tokens=%d",
        timings.total_sec,
        timings.llm_sec,
        timings.parse_sec,
        timings.codec_sec,
        timings.best_of_n_sec or 0.0,
        timings.asr_sec or 0.0,
        rtf,
        len(tokens),
    )

    wav_bytes = write_wav_bytes(audio, codec_sample_rate)
    if output_format == "wav":
        return StreamingResponse(
            io.BytesIO(wav_bytes),
            media_type="audio/wav",
            headers={"Content-Disposition": "attachment; filename=tts.wav"},
        )

    audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
    response = TTSResponse(
        audio=audio_b64,
        format="base64",
        sample_rate=codec_sample_rate,
        token_count=len(tokens),
        timings=timings,
        normalized_text=normalized,
    )
    return JSONResponse(content=response.model_dump())


@dataclass
class _ResolvedBestOfN:
    enabled: bool
    n: int
    language: str


def _resolve_best_of_n(request: TTSRequest, config) -> _ResolvedBestOfN:
    if not config.best_of_n_enabled:
        if request.best_of_n and request.best_of_n.enabled:
            raise HTTPException(status_code=400, detail="best_of_n is disabled on the server")
        return _ResolvedBestOfN(
            enabled=False,
            n=1,
            language=config.best_of_n_language,
        )

    req = request.best_of_n or BestOfNConfig()
    n = req.n if req.n is not None else config.best_of_n_default
    n = max(1, min(n, config.best_of_n_max))
    enabled = req.enabled if req.enabled is not None else (n > 1)
    language = (req.language or config.best_of_n_language).lower()
    if language not in {"ja", "en", "auto"}:
        language = "auto"
    if not enabled:
        n = 1
    return _ResolvedBestOfN(
        enabled=enabled,
        n=n,
        language=language,
    )


async def _fetch_llm_candidates(
    llm_client: LLMClient,
    messages: list[dict[str, Any]],
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    repetition_penalty: float,
    presence_penalty: float,
    frequency_penalty: float,
    n: int,
) -> list[str]:
    if n <= 1:
        text = await llm_client.chat(
            messages=messages,
            model=model,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
        )
        return [text]

    tasks = [
        llm_client.chat(
            messages=messages,
            model=model,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
        )
        for _ in range(n)
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    texts: list[str] = []
    for result in results:
        if isinstance(result, Exception):
            logger.warning("LLM candidate failed: %s", result)
            continue
        texts.append(result)
    if not texts:
        raise RuntimeError("All LLM candidate requests failed.")
    return texts


async def _read_reference_file(file: UploadFile) -> bytes:
    config = get_config()
    audio_config = get_audio_config()
    max_bytes = config.max_reference_mb * 1024 * 1024
    if file.filename:
        ext = ("." + file.filename.rsplit(".", 1)[-1]).lower() if "." in file.filename else ""
        if ext not in audio_config.allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported audio extension: {ext}",
            )
    chunks: list[bytes] = []
    total = 0
    chunk_size = 1024 * 1024
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=400,
                detail=f"reference audio too large (max {config.max_reference_mb} MB)",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _strip_base64_whitespace(data: str) -> str:
    return "".join(data.split())


def _estimate_base64_decoded_size(data: str) -> int:
    if not data:
        return 0
    padding_len = len(data) - len(data.rstrip("="))
    return max(0, (len(data) * 3) // 4 - padding_len)


def _resolve_output_format(output: OutputConfig | None, default_format: str) -> str:
    if output and output.format:
        return output.format
    return default_format


def _resolve_stream_output(output: OutputConfig | None) -> bool:
    if output is None or output.stream is None:
        return False
    return output.stream


async def _is_request_disconnected(client_request: Request | None) -> bool:
    if client_request is None:
        return False
    try:
        return await client_request.is_disconnected()
    except RuntimeError:
        return True


async def _ensure_request_connected(client_request: Request | None) -> None:
    if await _is_request_disconnected(client_request):
        raise asyncio.CancelledError("Client disconnected.")


async def _wait_for_disconnect(client_request: Request) -> None:
    while True:
        if await _is_request_disconnected(client_request):
            return
        await asyncio.sleep(0.1)


async def _await_with_disconnect(awaitable, client_request: Request | None):
    if client_request is None:
        return await awaitable
    op_task = asyncio.create_task(awaitable)
    disconnect_task = asyncio.create_task(_wait_for_disconnect(client_request))
    done, _ = await asyncio.wait(
        {op_task, disconnect_task},
        return_when=asyncio.FIRST_COMPLETED,
    )
    if disconnect_task in done:
        op_task.cancel()
        with suppress(asyncio.CancelledError):
            await op_task
        raise asyncio.CancelledError("Client disconnected.")
    disconnect_task.cancel()
    with suppress(asyncio.CancelledError):
        await disconnect_task
    return await op_task


def _sanitize_voice_id(voice_id: str) -> str:
    normalized = voice_id.strip()
    if not normalized:
        raise HTTPException(status_code=400, detail="Invalid voice_id: empty value.")
    if normalized in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid voice_id.")
    if any(sep in normalized for sep in ("/", "\\", "\x00")):
        raise HTTPException(status_code=400, detail="Invalid voice_id.")
    return normalized


def _resolve_voice_path(voice_id: str, voices_dir: Path) -> Path:
    safe_voice_id = _sanitize_voice_id(voice_id)
    base_dir = voices_dir.resolve()
    path = (base_dir / f"{safe_voice_id}.wav").resolve()
    try:
        path.relative_to(base_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid voice_id.") from exc
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Voice '{safe_voice_id}' not found in {base_dir}.",
        )
    return path


def _trim_reference(waveform: torch.Tensor, sample_rate: int, max_seconds: float) -> torch.Tensor:
    if max_seconds <= 0:
        return waveform
    max_samples = int(sample_rate * max_seconds)
    if waveform.numel() > max_samples:
        original_sec = waveform.numel() / sample_rate
        logger.info(
            "Reference audio trimmed: %.2fs -> %.2fs (max %.2fs)",
            original_sec,
            max_seconds,
            max_seconds,
        )
        return waveform[:max_samples]
    return waveform


def _configure_torch(config):
    try:
        import torch
    except Exception:
        return
    uvicorn_logger = logging.getLogger("uvicorn.error")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    uvicorn_logger.info("Enabled TF32 matmul/cudnn")


def _build_streaming_wav_header(sample_rate: int, channels: int = 1, bits_per_sample: int = 16) -> bytes:
    byte_rate = sample_rate * channels * bits_per_sample // 8
    block_align = channels * bits_per_sample // 8
    riff_size = 0xFFFFFFFF
    data_size = 0xFFFFFFFF
    return b"".join(
        [
            b"RIFF",
            struct.pack("<I", riff_size),
            b"WAVE",
            b"fmt ",
            struct.pack("<IHHIIHH", 16, 1, channels, sample_rate, byte_rate, block_align, bits_per_sample),
            b"data",
            struct.pack("<I", data_size),
        ]
    )


def _pcm16_bytes_from_audio_range(
    audio: torch.Tensor, start_sample: int, end_sample: int | None = None
) -> tuple[bytes, int]:
    audio = audio.flatten()
    total_samples = int(audio.numel())
    if end_sample is None:
        end_sample = total_samples
    end_sample = max(0, min(end_sample, total_samples))
    if end_sample <= start_sample:
        return b"", 0
    delta = audio[start_sample:end_sample].detach().to(dtype=torch.float32, device="cpu")
    if delta.numel() == 0:
        return b"", 0
    delta = torch.clamp(delta, -1.0, 1.0)
    pcm = (delta * 32767.0).round().to(torch.int16).numpy()
    return pcm.tobytes(), int(delta.numel())


async def _iter_llm_speech_tokens(
    llm_stream: AsyncIterator[str],
) -> AsyncIterator[int]:
    text_buffer = ""
    async for chunk in llm_stream:
        text_buffer += chunk
        cursor = 0
        for match in TOKEN_PATTERN.finditer(text_buffer):
            if match.end() <= cursor:
                continue
            cursor = match.end()
            yield int(match.group(1))
        if cursor > 0:
            text_buffer = text_buffer[cursor:]


async def _run_tts_streaming(
    request: TTSRequest,
    normalized_text: str,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    repetition_penalty: float,
    presence_penalty: float,
    frequency_penalty: float,
    messages: list[dict[str, Any]],
    reference_bytes: bytes | None,
    codec_service: MioCodecService,
    llm_client: LLMClient,
    config,
    client_request: Request | None = None,
):
    reference_waveform = None
    global_embedding = None
    if request.reference is None:
        raise HTTPException(status_code=400, detail="reference is required")

    if request.reference.type == "base64":
        if reference_bytes is None:
            if not request.reference.data:
                raise HTTPException(status_code=400, detail="reference.data is required")
            try:
                payload = request.reference.data
                if "base64," in payload:
                    payload = payload.split("base64,", 1)[1]
                max_bytes = config.max_reference_mb * 1024 * 1024
                payload = _strip_base64_whitespace(payload)
                estimated_size = _estimate_base64_decoded_size(payload)
                if estimated_size > max_bytes:
                    raise HTTPException(
                        status_code=400,
                        detail=f"reference audio too large (max {config.max_reference_mb} MB)",
                    )
                reference_bytes = base64.b64decode(payload, validate=True)
                if len(reference_bytes) > max_bytes:
                    raise HTTPException(
                        status_code=400,
                        detail=f"reference audio too large (max {config.max_reference_mb} MB)",
                    )
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=400, detail="invalid base64 reference") from exc
        try:
            reference_waveform = load_reference_audio_bytes(reference_bytes, codec_service.sample_rate)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="invalid reference audio") from exc
        reference_waveform = _trim_reference(
            reference_waveform, codec_service.sample_rate, config.max_reference_seconds
        )
    elif request.reference.type == "preset":
        preset_id = request.reference.preset_id
        if not preset_id:
            raise HTTPException(status_code=400, detail="reference.preset_id is required")
        try:
            global_embedding = codec_service.load_preset_embedding(preset_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    elif request.reference.type == "voice":
        voice_id = request.reference.voice_id
        if not voice_id:
            raise HTTPException(status_code=400, detail="reference.voice_id is required")
        voice_path = _resolve_voice_path(voice_id, config.voices_dir)
        try:
            reference_waveform = load_reference_audio_path(str(voice_path), codec_service.sample_rate)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="invalid voice reference audio") from exc
        reference_waveform = _trim_reference(
            reference_waveform, codec_service.sample_rate, config.max_reference_seconds
        )
    else:
        raise HTTPException(status_code=400, detail="unsupported reference.type")

    decode_stride = 20
    seam_holdback_sec = 0.20
    sample_rate = codec_service.sample_rate

    async def _audio_generator() -> AsyncIterator[bytes]:
        token_count = 0
        emitted_samples = 0
        last_decoded_tokens = 0
        tokens: list[int] = []
        holdback_samples = max(0, int(sample_rate * seam_holdback_sec))
        t0 = time.perf_counter()
        yield _build_streaming_wav_header(sample_rate)
        try:
            llm_stream = llm_client.chat_stream(
                messages=messages,
                model=model,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
            )
            async for token in _iter_llm_speech_tokens(llm_stream):
                if await _is_request_disconnected(client_request):
                    logger.info("Client disconnected; aborting streaming generation.")
                    return
                tokens.append(token)
                token_count += 1
                if (len(tokens) - last_decoded_tokens) < decode_stride:
                    continue
                if await _is_request_disconnected(client_request):
                    logger.info("Client disconnected; aborting streaming synthesis.")
                    return
                audio = codec_service.synthesize(tokens, reference_waveform, global_embedding)
                emittable_end = max(0, int(audio.numel()) - holdback_samples)
                pcm_chunk, emitted = _pcm16_bytes_from_audio_range(
                    audio, emitted_samples, emittable_end
                )
                if pcm_chunk:
                    yield pcm_chunk
                emitted_samples += emitted
                last_decoded_tokens = len(tokens)

            if tokens and len(tokens) != last_decoded_tokens:
                if await _is_request_disconnected(client_request):
                    logger.info("Client disconnected; skipping final streaming flush.")
                    return
                audio = codec_service.synthesize(tokens, reference_waveform, global_embedding)
                pcm_chunk, emitted = _pcm16_bytes_from_audio_range(audio, emitted_samples)
                if pcm_chunk:
                    yield pcm_chunk
                emitted_samples += emitted

            total_sec = time.perf_counter() - t0
            audio_sec = float(emitted_samples) / float(sample_rate) if sample_rate > 0 else 0.0
            rtf = total_sec / audio_sec if audio_sec > 0 else 0.0
            logging.getLogger("uvicorn.error").info(
                "TTS stream timings: total=%.3fs audio=%.3fs rtf=%.3f tokens=%d text_len=%d",
                total_sec,
                audio_sec,
                rtf,
                token_count,
                len(normalized_text),
            )
        except Exception:
            logger.exception("Streaming TTS failed")
            raise

    return StreamingResponse(_audio_generator(), media_type="audio/wav")

