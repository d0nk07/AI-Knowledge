# -*- coding: utf-8 -*-
"""本地 Qwen3-Embedding-0.6B 嵌入服务管理（通过 llama-server 提供 OpenAI 兼容 /v1/embeddings 接口）。

要点：
1. 默认纯 CPU（-ngl 0），不占用 RTX 5060 8GB 显存，不与 Qwen4 推理冲突。
2. 使用 subprocess.Popen 列表传参（正确处理带空格的模型路径）。
3. 本地请求使用空 ProxyHandler，绕过系统代理。
4. 绑定 Windows Job Object（KILL_ON_JOB_CLOSE），主进程被杀/崩溃时系统自动杀掉嵌入子进程。
5. 按小批次加锁：后台建库期间，前台单次查询只需等待当前小批次（约 1 秒内），不会被长时间阻塞。
"""
import atexit
import ctypes
import json
import logging
import os
import secrets
import socket
import subprocess
import threading
import time
import urllib.request

import numpy as np

import kb_config as cfg

logger = logging.getLogger("kb.embed")

_QUERY_PREFIX = cfg.QUERY_PREFIX


def free_gpu_mib() -> int:
    """只读查询当前 GPU 空闲显存（MiB）；nvidia-smi 不可用或超时时返回 -1（触发上层保守回退纯 CPU）。"""
    try:
        creationflags = 0x08000000 if os.name == "nt" else 0
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, creationflags=creationflags,
        )
        if r.returncode == 0 and r.stdout.strip():
            return int(r.stdout.strip().splitlines()[0].strip())
    except Exception:
        pass
    return -1


class Embedder:
    def __init__(self, threads: int = 8, gpu_layers: int = 0):
        self.threads = threads
        self.gpu_layers = gpu_layers
        self.proc = None
        self.port = None
        self.api_key = None
        self.lock = threading.RLock()
        self._job_handle = None
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        atexit.register(self.close)

    def _free_port(self) -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def _attach_kill_on_close_job(self, pid: int):
        """把子进程加入带 KILL_ON_JOB_CLOSE 的 Windows Job，防止成为孤儿进程残留 CPU。"""
        if os.name != "nt":
            return
        try:
            kernel32 = ctypes.windll.kernel32
            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return

            class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_longlong),
                    ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", ctypes.c_uint32),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", ctypes.c_uint32),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", ctypes.c_uint32),
                    ("SchedulingClass", ctypes.c_uint32),
                ]

            class IO_COUNTERS(ctypes.Structure):
                _fields_ = [("ReadOperationCount", ctypes.c_ulonglong),
                            ("WriteOperationCount", ctypes.c_ulonglong),
                            ("OtherOperationCount", ctypes.c_ulonglong),
                            ("ReadTransferCount", ctypes.c_ulonglong),
                            ("WriteTransferCount", ctypes.c_ulonglong),
                            ("OtherTransferCount", ctypes.c_ulonglong)]

            class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                            ("IoInfo", IO_COUNTERS),
                            ("ProcessMemoryLimit", ctypes.c_size_t),
                            ("JobMemoryLimit", ctypes.c_size_t),
                            ("PeakProcessMemoryUsed", ctypes.c_size_t),
                            ("PeakJobMemoryUsed", ctypes.c_size_t)]

            info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            # JobObjectExtendedLimitInformation = 9
            ok = kernel32.SetInformationJobObject(
                job, 9, ctypes.byref(info), ctypes.sizeof(info)
            )
            if ok:
                h_proc = kernel32.OpenProcess(0x0100 | 0x0400, False, pid)  # SET_QUOTA | TERMINATE... 使用 ALL_ACCESS 更稳妥
                if not h_proc:
                    h_proc = kernel32.OpenProcess(0x1F0FFF, False, pid)
                if h_proc:
                    kernel32.AssignProcessToJobObject(job, h_proc)
                    kernel32.CloseHandle(h_proc)
                    self._job_handle = job
                    return
            if job:
                kernel32.CloseHandle(job)
        except Exception as e:
            logger.warning("Job Object 绑定失败（不影响正常关闭，但崩溃兜底减弱）: %s", e)

    def _start(self):
        if not cfg.LLAMA_SERVER_EXE.is_file():
            raise FileNotFoundError(f"未找到 llama-server: {cfg.LLAMA_SERVER_EXE}")
        if not cfg.EMBED_MODEL_PATH.is_file():
            raise FileNotFoundError(f"未找到嵌入模型: {cfg.EMBED_MODEL_PATH}")

        self.port = self._free_port()
        self.api_key = secrets.token_hex(16)
        log_path = cfg.LOGS_DIR / "embed_server.log"
        logf = open(log_path, "ab", buffering=0)
        args = [
            str(cfg.LLAMA_SERVER_EXE),
            "-m", str(cfg.EMBED_MODEL_PATH),
            "--embedding", "--pooling", "last",
            "-ngl", str(self.gpu_layers),
            "-c", str(cfg.EMBED_CTX),
            "-b", ("8192" if self.gpu_layers > 0 else "2048"),
            "-ub", ("1024" if self.gpu_layers > 0 else "2048"), "-np", "1",
            "-t", str(self.threads), "-tb", str(self.threads),
            "--host", "127.0.0.1", "--port", str(self.port),
            "--api-key", self.api_key,
            "--offline", "--no-webui", "--no-warmup", "--log-disable",
        ]
        env = dict(os.environ)
        env["TEMP"] = str(cfg.TEMP_DIR)
        env["TMP"] = str(cfg.TEMP_DIR)
        creationflags = 0x08000000  # CREATE_NO_WINDOW，不弹黑框
        self.proc = subprocess.Popen(
            args, cwd=str(cfg.TEMP_DIR), stdout=logf, stderr=subprocess.STDOUT,
            env=env, creationflags=creationflags,
        )
        logf.close()  # 子进程已继承句柄，父进程可关闭自己的副本
        self._attach_kill_on_close_job(self.proc.pid)

        deadline = time.time() + 45
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"嵌入服务启动失败，退出码 {self.proc.returncode}，详见 {log_path}")
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{self.port}/health",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
                with self.opener.open(req, timeout=2) as r:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        logger.info("嵌入服务已就绪: 127.0.0.1:%s pid=%s ngl=%s", self.port, self.proc.pid, self.gpu_layers)
                        return
            except Exception:
                time.sleep(0.3)
        self.close()
        raise TimeoutError("嵌入服务 45 秒内未就绪")

    def _ensure_running(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        self._start()

    def embed(self, texts: list[str], is_query: bool = False, batch_size: int = 16) -> list[list[float]]:
        if not texts:
            return []
        # GPU 下每条 HTTP 请求放 32 条序列，充分喂满并行批处理（llama.cpp 内部按 -b/-ub 拆微批）
        eff_bs = 32 if self.gpu_layers > 0 else batch_size
        result: list[list[float]] = []
        for start in range(0, len(texts), eff_bs):
            chunk = texts[start:start + eff_bs]
            batch_result = self._embed_batch_with_retry(chunk, is_query)
            result.extend(batch_result)
            # 后台大批量建库时，每小批之间短暂让出锁，保证前台检索查询秒回
            if len(texts) > eff_bs:
                time.sleep(0.03)
        return result

    def _embed_batch_with_retry(self, batch: list[str], is_query: bool) -> list[list[float]]:
        payload_items = []
        for t in batch:
            t = (t or "").strip()
            if not t:
                t = " "
            # 防止超长单块超出 -c 4096 上下文（预留特殊 token 余量）
            t = t[:5000]
            payload_items.append((_QUERY_PREFIX + t) if is_query else t)

        body = json.dumps({"model": "qwen3-embedding-0.6b", "input": payload_items}).encode("utf-8")
        last_err = None
        for attempt in range(3):
            try:
                with self.lock:
                    self._ensure_running()
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{self.port}/v1/embeddings",
                        data=body,
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {self.api_key}",
                        },
                    )
                    with self.opener.open(req, timeout=120) as r:
                        data = json.loads(r.read().decode("utf-8"))
                vecs = []
                for item in data["data"]:
                    arr = np.asarray(item["embedding"], dtype=np.float32)
                    norm = float(np.linalg.norm(arr))
                    if norm > 0:
                        arr = arr / norm
                    vecs.append(arr.tolist())
                return vecs
            except Exception as e:
                last_err = e
                logger.warning("嵌入请求第 %d 次失败: %s", attempt + 1, e)
                with self.lock:
                    self.close()
                    # 若当前在 GPU 模式且报错（如 CUDA OOM 或被新启动的模型抢占显存），本实例立即降级为纯 CPU 重试
                    if self.gpu_layers > 0:
                        logger.warning("GPU 嵌入不可用，自动回退纯 CPU (-ngl 0) 继续执行")
                        self.gpu_layers = 0
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"嵌入请求连续失败: {last_err}")

    def close(self):
        with self.lock:
            p = self.proc
            self.proc = None
            if p is not None:
                try:
                    if p.poll() is None:
                        p.kill()
                        p.wait(timeout=10)
                except Exception:
                    pass
            if self._job_handle and os.name == "nt":
                try:
                    ctypes.windll.kernel32.CloseHandle(self._job_handle)
                except Exception:
                    pass
                self._job_handle = None
