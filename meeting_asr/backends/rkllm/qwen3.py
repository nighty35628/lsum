from __future__ import annotations
import asyncio
import ctypes as C
import logging
import threading
from pathlib import Path
from typing import AsyncIterator, Optional

from meeting_asr.config.schema import LLMRkllmConfig
from meeting_asr.interfaces.llm import LLMBackend

log = logging.getLogger(__name__)


# ---- ctypes mirror of rkllm.h (rknn-llm Linux runtime) ----

class _RKLLMExtendParam(C.Structure):
    _fields_ = [
        ("base_domain_id", C.c_int32),
        ("embed_flash", C.c_int8),
        ("enabled_cpus_num", C.c_int8),
        ("enabled_cpus_mask", C.c_uint32),
        ("n_batch", C.c_uint8),
        ("use_cross_attn", C.c_int8),
        ("reserved", C.c_uint8 * 104),
    ]


class _RKLLMParam(C.Structure):
    _fields_ = [
        ("model_path", C.c_char_p),
        ("max_context_len", C.c_int32),
        ("max_new_tokens", C.c_int32),
        ("top_k", C.c_int32),
        ("n_keep", C.c_int32),
        ("top_p", C.c_float),
        ("temperature", C.c_float),
        ("repeat_penalty", C.c_float),
        ("frequency_penalty", C.c_float),
        ("presence_penalty", C.c_float),
        ("mirostat", C.c_int32),
        ("mirostat_tau", C.c_float),
        ("mirostat_eta", C.c_float),
        ("skip_special_token", C.c_bool),
        ("is_async", C.c_bool),
        ("img_start", C.c_char_p),
        ("img_end", C.c_char_p),
        ("img_content", C.c_char_p),
        ("extend_param", _RKLLMExtendParam),
    ]


class _RKLLMEmbedInput(C.Structure):
    _fields_ = [("embed", C.POINTER(C.c_float)), ("n_tokens", C.c_size_t)]


class _RKLLMTokenInput(C.Structure):
    _fields_ = [("input_ids", C.POINTER(C.c_int32)), ("n_tokens", C.c_size_t)]


class _RKLLMMultiModalInput(C.Structure):
    _fields_ = [
        ("prompt", C.c_char_p),
        ("image_embed", C.POINTER(C.c_float)),
        ("n_image_tokens", C.c_size_t),
        ("n_image", C.c_size_t),
        ("image_width", C.c_size_t),
        ("image_height", C.c_size_t),
    ]


class _RKLLMInputUnion(C.Union):
    _fields_ = [
        ("prompt_input", C.c_char_p),
        ("embed_input", _RKLLMEmbedInput),
        ("token_input", _RKLLMTokenInput),
        ("multimodal_input", _RKLLMMultiModalInput),
    ]


class _RKLLMInput(C.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("role", C.c_char_p),
        ("enable_thinking", C.c_bool),
        ("input_type", C.c_int),
        ("u", _RKLLMInputUnion),
    ]


class _RKLLMLoraParam(C.Structure):
    _fields_ = [("lora_adapter_name", C.c_char_p)]


class _RKLLMPromptCacheParam(C.Structure):
    _fields_ = [("save_prompt_cache", C.c_int), ("prompt_cache_path", C.c_char_p)]


class _RKLLMInferParam(C.Structure):
    _fields_ = [
        ("mode", C.c_int),
        ("lora_params", C.POINTER(_RKLLMLoraParam)),
        ("prompt_cache_params", C.POINTER(_RKLLMPromptCacheParam)),
        ("keep_history", C.c_int),
    ]


class _RKLLMResultLastHiddenLayer(C.Structure):
    _fields_ = [
        ("hidden_states", C.POINTER(C.c_float)),
        ("embd_size", C.c_int),
        ("num_tokens", C.c_int),
    ]


class _RKLLMResultLogits(C.Structure):
    _fields_ = [
        ("logits", C.POINTER(C.c_float)),
        ("vocab_size", C.c_int),
        ("num_tokens", C.c_int),
    ]


class _RKLLMPerfStat(C.Structure):
    _fields_ = [
        ("prefill_time_ms", C.c_float),
        ("prefill_tokens", C.c_int),
        ("generate_time_ms", C.c_float),
        ("generate_tokens", C.c_int),
        ("memory_usage_mb", C.c_float),
    ]


class _RKLLMResult(C.Structure):
    _fields_ = [
        ("text", C.c_char_p),
        ("token_id", C.c_int32),
        ("last_hidden_layer", _RKLLMResultLastHiddenLayer),
        ("logits", _RKLLMResultLogits),
        ("perf", _RKLLMPerfStat),
    ]


_LLMResultCallback = C.CFUNCTYPE(
    C.c_int, C.POINTER(_RKLLMResult), C.c_void_p, C.c_int
)


RKLLM_INPUT_PROMPT = 0
RKLLM_INFER_GENERATE = 0
RKLLM_RUN_NORMAL = 0
RKLLM_RUN_WAITING = 1
RKLLM_RUN_FINISH = 2
RKLLM_RUN_ERROR = 3


class Qwen3RKLLM(LLMBackend):
    """Qwen3 via librkllmrt.so on the RK3588 NPU.

    We format ChatML ourselves and use a pass-through chat template so the
    library emits exactly what we asked for. Thinking mode is disabled by
    injecting `<think>\\n\\n</think>\\n\\n` after the assistant turn opener.
    """

    def __init__(self, cfg: LLMRkllmConfig):
        self.cfg = cfg
        model_path = Path(cfg.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"RKLLM model missing: {model_path}")

        # On-device lib; ld.so.conf handles search path.
        self._lib = C.CDLL("librkllmrt.so")
        self._bind_api()

        param = self._lib.rkllm_createDefaultParam()
        param.model_path = str(model_path).encode("utf-8")
        param.max_context_len = cfg.max_context
        param.max_new_tokens = 2048
        param.top_k = 20
        param.top_p = 0.8
        param.temperature = 0.6
        param.repeat_penalty = 1.1
        param.frequency_penalty = 0.0
        param.presence_penalty = 0.0
        param.mirostat = 0
        param.skip_special_token = True
        param.is_async = False
        # Prefer the four A76 big cores (CPU4..7) for prefill/decode.
        param.extend_param.enabled_cpus_num = 4
        param.extend_param.enabled_cpus_mask = 0xF0
        param.extend_param.n_batch = 1

        self._handle = C.c_void_p()
        self._cb = _LLMResultCallback(self._raw_callback)

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._queue: Optional[asyncio.Queue] = None

        log.info("rkllm_init model=%s ctx=%d", model_path, cfg.max_context)
        ret = self._lib.rkllm_init(C.byref(self._handle), C.byref(param), self._cb)
        if ret != 0:
            raise RuntimeError(f"rkllm_init failed: {ret}")

        # Pass-through: we format ChatML ourselves.
        self._lib.rkllm_set_chat_template(self._handle, b"", b"", b"")
        log.info("RKLLM ready")

        self._run_lock = threading.Lock()

    def _bind_api(self) -> None:
        L = self._lib
        L.rkllm_createDefaultParam.restype = _RKLLMParam
        L.rkllm_createDefaultParam.argtypes = []
        L.rkllm_init.restype = C.c_int
        L.rkllm_init.argtypes = [
            C.POINTER(C.c_void_p), C.POINTER(_RKLLMParam), _LLMResultCallback,
        ]
        L.rkllm_run.restype = C.c_int
        L.rkllm_run.argtypes = [
            C.c_void_p, C.POINTER(_RKLLMInput),
            C.POINTER(_RKLLMInferParam), C.c_void_p,
        ]
        L.rkllm_abort.restype = C.c_int
        L.rkllm_abort.argtypes = [C.c_void_p]
        L.rkllm_destroy.restype = C.c_int
        L.rkllm_destroy.argtypes = [C.c_void_p]
        L.rkllm_set_chat_template.restype = C.c_int
        L.rkllm_set_chat_template.argtypes = [
            C.c_void_p, C.c_char_p, C.c_char_p, C.c_char_p,
        ]

    def _raw_callback(self, result_ptr, userdata, state) -> int:
        q = self._queue
        loop = self._loop
        if q is None or loop is None:
            return 0
        if state == RKLLM_RUN_NORMAL:
            raw = result_ptr.contents.text
            if raw:
                try:
                    s = raw.decode("utf-8", errors="replace")
                except Exception:
                    s = ""
                if s:
                    loop.call_soon_threadsafe(q.put_nowait, s)
        elif state in (RKLLM_RUN_FINISH, RKLLM_RUN_ERROR):
            loop.call_soon_threadsafe(q.put_nowait, None)
        # RKLLM_RUN_WAITING: mid-UTF8, skip.
        return 0

    @staticmethod
    def _format_chatml(messages: list[dict], enable_thinking: bool) -> str:
        parts: list[str] = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        if not enable_thinking:
            # Qwen3 convention to suppress chain-of-thought.
            parts.append("<think>\n\n</think>\n\n")
        return "".join(parts)

    async def generate(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 512,
        temperature: float = 0.3,
        enable_thinking: bool = False,
    ) -> AsyncIterator[str]:
        prompt = self._format_chatml(messages, enable_thinking)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        # Library is not re-entrant; serialize concurrent callers.
        await loop.run_in_executor(None, self._run_lock.acquire)
        try:
            self._loop = loop
            self._queue = queue

            inp = _RKLLMInput()
            inp.role = b"user"
            inp.enable_thinking = enable_thinking
            inp.input_type = RKLLM_INPUT_PROMPT
            inp.prompt_input = prompt.encode("utf-8")

            infer = _RKLLMInferParam()
            infer.mode = RKLLM_INFER_GENERATE
            infer.lora_params = None
            infer.prompt_cache_params = None
            infer.keep_history = 0

            def _runner():
                ret = self._lib.rkllm_run(
                    self._handle, C.byref(inp), C.byref(infer), None,
                )
                if ret != 0:
                    log.error("rkllm_run failed: %d", ret)
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            fut = loop.run_in_executor(None, _runner)
            emitted = 0
            aborted = False
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    yield item
                    emitted += 1
                    if emitted >= max_tokens:
                        self._lib.rkllm_abort(self._handle)
                        aborted = True
                        break
            finally:
                if aborted:
                    # Drain the terminal sentinel posted by the callback.
                    try:
                        while True:
                            rest = await asyncio.wait_for(queue.get(), timeout=2.0)
                            if rest is None:
                                break
                    except asyncio.TimeoutError:
                        pass
                try:
                    await fut
                except Exception:
                    pass
        finally:
            self._loop = None
            self._queue = None
            self._run_lock.release()

    def __del__(self):
        try:
            handle = getattr(self, "_handle", None)
            if handle and handle.value:
                self._lib.rkllm_destroy(handle)
        except Exception:
            pass
