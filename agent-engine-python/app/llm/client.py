import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

import litellm

from app.core.config import get_settings
from app.core.errors import AppException, ErrorCode

logger = logging.getLogger(__name__)


def _to_openai_compatible_model(model: str) -> str:
    """将模型名转换为 LiteLLM 识别的 OpenAI 兼容格式。

    如果用户填写的模型名已经带了斜杠前缀（例如 ollama/qwen2.5），就原样保留；
    否则自动加上 openai/ 前缀，告诉 LiteLLM 按标准 OpenAI 接口协议去请求 api_base。
    """
    if "/" in model:
        return model
    return f"openai/{model}"


def _build_endpoint_kwargs(api_base: str, api_key: str, timeout: float) -> dict[str, Any]:
    """把超时时间、接口地址和密钥组装成字典，方便统一传给 LiteLLM。"""
    kwargs: dict[str, Any] = {"timeout": timeout}
    if api_base:
        kwargs["api_base"] = api_base
    if api_key:
        kwargs["api_key"] = api_key
    return kwargs


def _classify_model_error(
    exc: Exception,
    *,
    default_code: ErrorCode,
    action_label: str,
) -> AppException:
    """把 LiteLLM / 上游模型服务抛出的底层异常映射为规范的 2xxxx/3xxxx 业务异常。

    会明确区分限流（429）、超时（504）、上下文超长（400）、鉴权失败（401）等场景，
    并准确标记 retryable 字段，方便调用方和重试逻辑判断是否值得重试。
    """
    exc_name = type(exc).__name__.lower()
    exc_text = str(exc)
    lower_text = exc_text.lower()
    status_code = getattr(exc, "status_code", None)

    # 1. 上游限流（HTTP 429）：属于可重试的瞬时故障
    if status_code == 429 or "ratelimit" in exc_name or "rate limit" in lower_text:
        return AppException(
            ErrorCode.LLM_RATE_LIMITED,
            f"{action_label}触发上游限流（429）：{exc_text}",
            http_status=429,
            retryable=True,
        )

    # 2. 请求超时：属于可重试的瞬时故障
    if "timeout" in exc_name or "timed out" in lower_text or status_code == 504:
        return AppException(
            ErrorCode.LLM_TIMEOUT,
            f"{action_label}超时：{exc_text}",
            http_status=504,
            retryable=True,
        )

    # 3. 上下文长度超限：重试多少次都没用，直接标为不可重试
    if "contextwindow" in exc_name or "maximum context length" in lower_text:
        return AppException(
            ErrorCode.CONTEXT_LENGTH_EXCEEDED,
            f"{action_label}超出模型上下文长度限制：{exc_text}",
            http_status=400,
            retryable=False,
        )

    # 4. 鉴权失败（API Key 错误或过期）：不可重试
    if status_code in (401, 403) or "authentication" in exc_name:
        return AppException(
            default_code,
            f"{action_label}鉴权失败，请检查模型 API Key 配置：{exc_text}",
            http_status=502,
            retryable=False,
        )

    # 5. 上游 5xx 服务端异常或网络抖动：标记可重试；4xx 参数错误标记不可重试
    is_client_error = isinstance(status_code, int) and 400 <= status_code < 500
    return AppException(
        default_code,
        f"{action_label}调用异常：{exc_text}",
        http_status=502,
        retryable=not is_client_error,
    )


async def _embed_single_batch_with_retry(
    *,
    batch: list[str],
    target_model: str,
    kwargs: dict[str, Any],
    max_retries: int,
    retry_base_seconds: float,
) -> Any:
    """对单个 Embedding 批次执行带指数退避的重试调用。

    只在遇到 429 限流、超时或上游 5xx 等瞬时故障时等待重试（1s -> 2s -> 4s），
    遇到 401 鉴权失败或 400 参数错误等不可重试故障时立刻终止。
    """
    last_app_exc: AppException | None = None
    total_attempts = max(0, max_retries) + 1

    for attempt in range(total_attempts):
        try:
            # **kwargs 会把字典拆成命名参数传进去（如 api_base=..., api_key=..., timeout=...）
            return await litellm.aembedding(model=target_model, input=batch, **kwargs)
        except Exception as exc:
            app_exc = _classify_model_error(
                exc,
                default_code=ErrorCode.EMBEDDING_FAILED,
                action_label="向量化模型",
            )
            last_app_exc = app_exc

            # 如果错误不可重试，或者已经用完所有重试次数，直接抛出
            if not app_exc.retryable or attempt >= total_attempts - 1:
                logger.exception(
                    "Embedding batch failed permanently (attempt %d/%d): model=%s",
                    attempt + 1,
                    total_attempts,
                    target_model,
                )
                raise app_exc from exc

            # 指数退避等待：第 1 次失败等 base*1s，第 2 次等 base*2s，第 3 次等 base*4s
            wait_seconds = retry_base_seconds * (2**attempt)
            logger.warning(
                "Embedding batch transient error (attempt %d/%d), retrying in %.1fs: %s",
                attempt + 1,
                total_attempts,
                wait_seconds,
                app_exc.message,
            )
            await asyncio.sleep(wait_seconds)

    # 理论上循环内必有 return 或 raise，此处仅作类型兜底
    if last_app_exc is not None:
        raise last_app_exc
    raise AppException(ErrorCode.EMBEDDING_FAILED, "向量化模型调用失败", http_status=502)


async def embed_texts(texts: list[str], model: str | None = None) -> list[list[float]]:
    """批量调用 OpenAI 兼容的向量化（Embedding）接口，把多段文本转成浮点数组。

    参数：
        texts: 待转换的文本列表。
        model: 可选模型名；不传时默认读取 .env 里的 EMBEDDING_MODEL。
    返回：
        与 texts 一一对应的二维浮点数列表（每条文本对应一个固定维度的向量）。
    """
    if not texts:
        return []

    # 1. 读取配置里的 Embedding 模型、接口地址、Key 与重试策略（留空时自动复用 LLM 配置）
    settings = get_settings()
    default_model, api_base, api_key = settings.resolve_embedding_endpoint()
    target_model = _to_openai_compatible_model(model or default_model)
    kwargs = _build_endpoint_kwargs(api_base, api_key, settings.llm_timeout_seconds)

    # 2. 按批次循环调用接口（每批独立带指数退避重试，避免偶发 429/抖动导致整篇文档白算）
    vectors: list[list[float]] = []
    batch_size = max(1, settings.embedding_batch_size)
    # range(0, 总数, 步长) 相当于 Java 的 for (int start = 0; start < len; start += batchSize)
    for start in range(0, len(texts), batch_size):
        # 列表切片 texts[start : end] 相当于 Java 的 subList(start, end)
        batch = texts[start : start + batch_size]
        resp = await _embed_single_batch_with_retry(
            batch=batch,
            target_model=target_model,
            kwargs=kwargs,
            max_retries=settings.embedding_max_retries,
            retry_base_seconds=settings.embedding_retry_base_seconds,
        )

        # 3. 接口返回顺序可能被打乱，按 item["index"] 从小到大排好序
        items = sorted(resp.data, key=lambda item: item["index"])

        # 4. 逐条转成 float 列表，并检查向量长度是否和数据库定义的维度一致
        for item in items:
            vec: list[float] = []
            for num in item["embedding"]:
                vec.append(float(num))

            if len(vec) != settings.embedding_dim:
                raise AppException(
                    ErrorCode.EMBEDDING_FAILED,
                    f"Embedding 维度不匹配：期望 {settings.embedding_dim}，实际 {len(vec)}",
                    http_status=500,
                )
            vectors.append(vec)

    return vectors


async def chat_completion(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    temperature: float = 0.1,
) -> str:
    """调用 OpenAI 兼容的对话（Chat）接口，等待模型完整生成后一次性返回文本。

    注：参数列表里的单独星号 `*` 表示后面的 model 和 temperature 调用时必须写参数名。
    """
    # 1. 解析生效的 Chat 模型和连接参数
    settings = get_settings()
    default_model, api_base, api_key = settings.resolve_llm_endpoint()
    target_model = _to_openai_compatible_model(model or default_model)
    kwargs = _build_endpoint_kwargs(api_base, api_key, settings.llm_timeout_seconds)

    # 2. 发起异步非流式请求，拿到第一条回复内容并去掉首尾空白
    try:
        resp = await litellm.acompletion(
            model=target_model,
            messages=messages,
            temperature=temperature,
            stream=False,
            **kwargs,
        )
        content = resp.choices[0].message.content
        if content is None:
            return ""
        return content.strip()
    except AppException:
        raise
    except Exception as exc:
        logger.exception("Chat completion failed: model=%s", target_model)
        raise _classify_model_error(
            exc,
            default_code=ErrorCode.LLM_TIMEOUT,
            action_label="大模型对话",
        ) from exc


async def stream_chat_completion(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    temperature: float = 0.1,
) -> AsyncIterator[str]:
    """调用 OpenAI 兼容的流式对话接口，每收到一小段文字就立刻吐给调用方。

    说明：函数内部使用 `yield` 关键字，相当于“异步数据流”，外层可以用 `async for` 逐段消费。
    """
    # 1. 解析生效的 Chat 模型和连接参数
    settings = get_settings()
    default_model, api_base, api_key = settings.resolve_llm_endpoint()
    target_model = _to_openai_compatible_model(model or default_model)
    kwargs = _build_endpoint_kwargs(api_base, api_key, settings.llm_timeout_seconds)

    # 2. 建立流式连接，逐块读取模型吐出的增量文本（delta）
    try:
        stream = await litellm.acompletion(
            model=target_model,
            messages=messages,
            temperature=temperature,
            stream=True,
            **kwargs,
        )
        async for chunk in stream:
            # getattr(对象, "属性名", 默认值) 用于安全读取字段，避免字段不存在时报错
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue

            delta = getattr(choices[0], "delta", None)
            if delta is None:
                continue

            content = getattr(delta, "content", None)
            if content:
                # yield 会把这一小段文字立刻推给外层，然后暂停在这里等待下一块数据
                yield content
    except AppException:
        raise
    except Exception as exc:
        logger.exception("Streaming chat completion failed: model=%s", target_model)
        raise _classify_model_error(
            exc,
            default_code=ErrorCode.LLM_TIMEOUT,
            action_label="大模型流式对话",
        ) from exc
