"""
FastAPI 接口层与项目闭环入口

负责承接前端的任务提交、任务取消、文件上传/下载、输出文件列表查询和
WebSocket 长连接。HTTP 接口只做轻量调度，真正的 Agent 执行放到后台
任务中；执行进度、工具调用和最终结果由 monitor 按 thread_id 推送给前端。
"""

import asyncio
import json
import re
import shutil
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import List

import uvicorn
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from redis.exceptions import RedisError

from pydantic import BaseModel

from app.api.task_queue import TaskQueue

from app.agent.main_agent import run_deep_agent
from app.api.monitor import manager
from app.config import get_settings

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """
    服务生命周期入口。

    启动时绑定当前事件循环到 WebSocket 管理器，确保后台 Agent 任务可以把
    monitor 事件投递回 FastAPI 所在的 loop。
    """
    loop = asyncio.get_running_loop()
    manager.set_loop(loop)
    print(f"[Server] WebSocket Manager bound to loop: {id(loop)}")
    settings = get_settings()
    queue = TaskQueue(settings) if settings.task_backend == "redis" else None
    _app.state.queue = queue
    publisher = None
    if settings.vector_backend == "qdrant":
        from app.retrieval.sync import publish_loop
        publisher = asyncio.create_task(publish_loop())
    try:
        if queue:
            await queue.setup()
        yield
    finally:
        if publisher:
            publisher.cancel()
            await asyncio.gather(publisher, return_exceptions=True)
        if queue:
            await queue.client.aclose()
        _app.state.queue = None
        if manager.loop is loop:
            manager.loop = None


# 当前文件位于 app/api/server.py，运行时目录统一收敛到 app 目录
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent

app = FastAPI(title="DeepResearch API", lifespan=lifespan)

# 保存 thread_id -> 后台 Agent 任务，用于同一会话任务替换和主动取消
active_tasks: dict[str, asyncio.Task] = {}

# output 保存每个会话最终工作区，前端只允许从这里浏览和下载生成文件
output_dir = project_root / "output"
output_dir.mkdir(exist_ok=True)

# updated 暂存用户上传文件，run_deep_agent 启动时会复制到对应 output/session_xxx
updated_dir = project_root / "updated"
updated_dir.mkdir(exist_ok=True)

# 教学项目通常前后端分别本地启动，这里放开跨域以便 Vite 页面直接调用 API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TaskRequest(BaseModel):
    """前端启动任务时提交的请求体。"""

    query: str
    thread_id: str | None = None
    # demo 默认同一个用户；跨会话记忆测试时可以传不同的 user_id
    user_id: str = "default_user"


# 本地审批恢复复用原任务的请求和用户。
thread_requests: dict[str, TaskRequest] = {}


class ApprovalRequest(BaseModel):
    """人工审批结果。

    两种写法都支持：
    - 多工具：{"decisions": {"call_1": {"approved": true, "reason": ""}, ...}}
    - 单工具：{"approved": true, "reason": ""}
    """

    decisions: dict[str, dict] | None = None
    approved: bool | None = None
    reason: str = ""


app.state.queue = None


@app.exception_handler(RedisError)
async def queue_unavailable(request, exc):
    return JSONResponse({"detail": "任务队列暂不可用"}, status_code=503)


async def enqueue(thread_id, payload, *, approval=False):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", thread_id):
        raise HTTPException(422, "无效的会话编号")
    job_id = await app.state.queue.submit(thread_id, payload, approval=approval)
    if job_id == "limited":
        raise HTTPException(429, "本分钟提交次数已达上限")
    if job_id == "full":
        raise HTTPException(429, "任务队列已满，请稍后重试")
    if job_id == "busy":
        raise HTTPException(409, "会话状态不允许此操作")
    if job_id == "missing":
        raise HTTPException(404, "任务不存在或已过期")
    return {"status": "queued", "thread_id": thread_id, "job_id": job_id}


@app.get("/api/task/{thread_id}")
async def task_status(thread_id: str):
    queue = app.state.queue
    if queue:
        job_id, status = await queue.client.hmget(queue.state(thread_id), "job_id", "status")
        if job_id:
            return {"thread_id": thread_id, "job_id": job_id, "status": status}
    raise HTTPException(404, "未找到队列任务")


@app.get("/api/health")
async def health():
    """健康检查：模型、数据库、RAG 索引、checkpointer、搜索后端。

    本地 demo/面试时先打开这个接口，能快速定位“为什么跑不起来”。
    """
    settings = get_settings()
    payload = {
        "status": "ok",
        "model": settings.llm_model,
        "db_backend": settings.db_backend,
        "rag_version": settings.rag_version,
        "context_strategy": settings.context_strategy,
        "memory_strategy": settings.memory_strategy,
        "prompt_version": settings.prompt_version,
        "checkpoint_backend": settings.checkpoint_backend,
        "search_backend": settings.search_backend,
    }

    payload["vector_backend"] = settings.vector_backend
    if settings.vector_backend == "qdrant":
        from app.retrieval.service import connection, local_encoder
        try:
            await asyncio.to_thread(lambda: connection().get_collections())
            payload["qdrant"] = "ok"
            encoder = await asyncio.to_thread(local_encoder, settings.local_embedding_dir)
            payload["encoder_dim"] = encoder.dim
        except Exception:
            payload.update(status="degraded", retrieval_error="Qdrant or local encoder unavailable")
    if settings.cross_encoder_dir:
        from app.retrieval.rerank import load_model
        try:
            await asyncio.to_thread(load_model, settings.cross_encoder_dir)
            payload["cross_encoder"] = "ok"
        except Exception:
            payload.update(status="degraded", cross_encoder="unavailable")
    payload["task_backend"] = settings.task_backend
    queue = app.state.queue
    if queue:
        try:
            payload["outstanding_jobs"] = await queue.client.xlen(queue.stream)
        except RedisError:
            payload.update(status="degraded", queue_error="redis unavailable")

    try:
        from app.tools.db import get_backend

        backend = get_backend()
        payload["db_tables"] = backend.list_tables()
    except Exception as exc:  # noqa: BLE001
        payload["status"] = "degraded"
        payload["db_error"] = str(exc)

    try:
        import json

        meta_path = settings.rag_index_dir / "meta.json"
        if meta_path.exists():
            payload["rag_index"] = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            payload["status"] = "degraded"
            payload["rag_error"] = f"索引不存在：{meta_path}"
    except Exception as exc:  # noqa: BLE001
        payload["status"] = "degraded"
        payload["rag_error"] = str(exc)

    return payload


@app.get("/api/memory")
async def list_memories(user_id: str = "default_user"):
    """查看某个用户的长期记忆（前端可做记忆面板）。"""
    from app.agent.memory.factory import get_memory_strategy

    strategy = get_memory_strategy()
    items = strategy.list_memories(user_id)
    return {
        "user_id": user_id,
        "strategy": strategy.name,
        "memories": [item.model_dump() for item in items],
    }


class MemoryFeedback(BaseModel):
    user_id: str
    helpful: bool


@app.put("/api/memory/{memory_id}/feedback")
async def rate_memory(memory_id: str, body: MemoryFeedback):
    from app.agent.memory.factory import get_memory_strategy

    strategy = get_memory_strategy()
    if not hasattr(strategy, "feedback"):
        raise HTTPException(409, "当前记忆策略不支持反馈")
    score = await asyncio.to_thread(
        strategy.feedback, body.user_id, memory_id, body.helpful
    )
    if score is None:
        raise HTTPException(404, "未找到可反馈的任务记忆")
    return {"memory_id": memory_id, "importance": score}


@app.delete("/api/memory/{memory_id}")
async def delete_memory(memory_id: str):
    """删除一条记忆（遗忘权）。"""
    from app.agent.memory.factory import get_memory_strategy

    get_memory_strategy().forget(memory_id)
    return {"status": "deleted", "memory_id": memory_id}


@app.get("/api/traces/{run_id}")
async def get_trace(run_id: str):
    """按 run_id/thread_id 读取 JSONL trace，用于排障和评测回放。"""
    import json

    settings = get_settings()
    # 只允许文件名，防止路径穿越
    safe_id = Path(run_id).name
    matches = sorted(settings.trace_dir.rglob(f"{safe_id}.jsonl"))
    if not matches:
        raise HTTPException(status_code=404, detail="trace 不存在")
    path = matches[-1]
    events = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {"run_id": safe_id, "path": str(path), "events": events}


def _forget_task(thread_id: str, task: asyncio.Task) -> None:
    """
    清理已结束任务的登记关系。

    done_callback 触发时，active_tasks 中可能已经被新任务替换；只有仍是同一个
    task 时才删除，避免误清理同 thread_id 下刚启动的新任务。
    """
    if active_tasks.get(thread_id) is task:
        active_tasks.pop(thread_id, None)
        if (
            task.cancelled()
            or task.exception() is not None
            or task.result() != "waiting_approval"
        ):
            thread_requests.pop(thread_id, None)


@app.post("/api/task")
async def run_task(request: TaskRequest):
    """
    启动一次 Agent 后台任务。

    HTTP 请求只负责创建后台协程并立即返回，后续执行轨迹、子智能体调用和最终
    答案都会由 monitor 通过 `/ws/{thread_id}` 推送给同一会话的前端。
    """
    thread_id = request.thread_id or str(uuid.uuid4())
    if app.state.queue:
        return await enqueue(thread_id, request.model_dump())

    # 同一个 thread_id 只保留一个活跃任务，新任务会先取消旧任务，避免并发写同一会话目录
    old_task = active_tasks.get(thread_id)
    if old_task and not old_task.done():
        old_task.cancel()

    # create_task 把长耗时 Agent 执行交给事件循环，接口本身不用等待最终结果
    thread_requests[thread_id] = request
    task = asyncio.create_task(
        run_deep_agent(request.query, thread_id, request.user_id)
    )
    active_tasks[thread_id] = task
    task.add_done_callback(lambda finished_task: _forget_task(thread_id, finished_task))

    return {"status": "started", "thread_id": thread_id}


@app.post("/api/task/{thread_id}/approve")
async def approve_task(thread_id: str, request: ApprovalRequest):
    """人工审批后恢复被 interrupt 挂起的任务。

    前端收到 WebSocket 的 `approval_required` 事件后，把决定提交到这里；
    后台会用同一个 thread_id 继续跑，并重新推送后续事件。

    注意：不传 decisions/approved 时按"拒绝"处理（fail-closed）。
    """
    original_request = thread_requests.get(thread_id)
    if not app.state.queue and original_request is None:
        raise HTTPException(status_code=404, detail="任务不存在或已结束")

    if request.decisions:
        resume_value = {"decisions": request.decisions}
    else:
        resume_value = {
            "approved": bool(request.approved),
            "reason": request.reason or ("用户批准" if request.approved else "用户拒绝"),
        }

    if app.state.queue:
        return await enqueue(thread_id, resume_value, approval=True)

    old_task = active_tasks.get(thread_id)
    if old_task and not old_task.done():
        old_task.cancel()

    task = asyncio.create_task(
        run_deep_agent(
            original_request.query,
            thread_id,
            original_request.user_id,
            resume=resume_value,
        )
    )
    active_tasks[thread_id] = task
    task.add_done_callback(lambda finished: _forget_task(thread_id, finished))
    return {"status": "resumed", "thread_id": thread_id}


@app.post("/api/task/{thread_id}/cancel")
async def cancel_task(thread_id: str):
    """
    取消指定 thread_id 对应的后台 Agent 任务。

    注意：取消会向 asyncio.Task 注入 CancelledError。若底层第三方工具正在执行不可中断
    的同步阻塞调用，任务可能需要等该调用返回后才会真正结束。
    """
    if app.state.queue:
        status = await app.state.queue.cancel(thread_id)
        if status == "missing":
            raise HTTPException(404, "无可取消的任务")
        return {"thread_id": thread_id, "status": status}

    task = active_tasks.get(thread_id)
    if not task or task.done():
        active_tasks.pop(thread_id, None)
        raise HTTPException(status_code=404, detail="任务不存在或已结束")

    # 先发出取消信号，再短暂等待协程响应；若底层阻塞中，则返回 cancelling 给前端继续展示状态
    task.cancel()
    try:
        await asyncio.wait_for(task, timeout=1.0)
    except asyncio.CancelledError:
        _forget_task(thread_id, task)
        return {"status": "cancelled", "thread_id": thread_id}
    except asyncio.TimeoutError:
        return {"status": "cancelling", "thread_id": thread_id}
    except Exception as e:
        _forget_task(thread_id, task)
        return {"status": "cancelled", "thread_id": thread_id, "message": str(e)}

    _forget_task(thread_id, task)
    return {"status": "cancelled", "thread_id": thread_id}


@app.post("/api/upload")
async def upload_files(files: List[UploadFile] = File(...), thread_id: str = Form(...)):
    """
    文件上传接口 (File Upload)。

    目标：
    1. 接收用户上传的一个或多个文件。
    2. 保存到 `updated/session_{thread_id}` 目录。
    3. 供 Agent 在后续任务中读取和分析。

    Args:
        files (List[UploadFile]): 文件对象列表。
        thread_id (str): 关联的任务会话 ID。
    """
    # 上传文件先按会话隔离保存，避免不同任务读取到彼此的附件
    target_dir = updated_dir / f"session_{thread_id}"
    target_dir.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    saved_files = []
    for file in files:
        # [v0 原实现] file_path = target_dir / file.filename
        # 修复：UploadFile.filename 可能包含 ../，必须只取 basename；
        # 同时做扩展名和大小校验，避免上传炸弹/路径穿越。
        safe_name = Path(file.filename or "upload.bin").name
        suffix = Path(safe_name).suffix.lower()
        if suffix not in settings.allowed_upload_ext_set:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的文件类型：{suffix or '无扩展名'}",
            )

        file_path = target_dir / safe_name
        # 直接复制文件流，避免大文件一次性读入内存
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        max_bytes = settings.upload_max_mb * 1024 * 1024
        if file_path.stat().st_size > max_bytes:
            file_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=413,
                detail=f"文件超过 {settings.upload_max_mb}MB 限制：{safe_name}",
            )
        saved_files.append(safe_name)

    return {"status": "uploaded", "files": saved_files}


@app.get("/api/download")
async def download_file(path: str):
    """
    文件下载接口 (File Download)。

    目标：
    1. 根据绝对路径下载文件。
    2. 严格的安全检查，防止越权访问。

    Args:
        path (str): 文件的绝对路径 (通常从 list_files 接口获取)。
    """
    try:
        # resolve 后再做 is_relative_to，防止 `../` 之类的路径穿越到 output 之外
        abs_path = Path(path).resolve()
        output_abs = output_dir.resolve()

        if not abs_path.is_relative_to(output_abs):
            return {"error": "拒绝访问: 只能下载输出目录下的文件"}
    except Exception:
        return {"error": "无效的路径参数"}

    if not abs_path.exists():
        return {"error": "文件不存在"}

    # FileResponse 会以流式响应返回文件内容，并让浏览器使用原文件名下载
    return FileResponse(abs_path, filename=abs_path.name)


@app.get("/api/files")
async def list_files(path: str):
    """
    文件列表查询接口 (File Explorer)。

    目标：
    1. 列出指定目录下的所有生成文件。
    2. 提供文件元数据（大小、修改时间、下载所需路径）。
    3. 严格的安全检查，防止路径遍历攻击。

    Args:
        path (str): 目标目录的绝对路径 (必须在 output 目录下)。
    """
    print(f"[DEBUG] 请求文件列表: {path}")

    try:
        # 和下载接口保持同一条安全边界：前端只能查看 output 目录内部内容
        abs_path = Path(path).resolve()
        output_abs = output_dir.resolve()

        if not abs_path.is_relative_to(output_abs):
            print(f"[ERROR] 拒绝访问: {abs_path} 不在 {output_abs} 目录下")
            return {"error": "拒绝访问: 只能访问输出目录下的文件"}

    except Exception as e:
        print(f"[ERROR] 路径解析失败: {e}")
        return {"error": f"路径无效: {e}"}

    if not abs_path.exists():
        return {"error": "目录不存在"}

    files = []
    try:
        # 递归返回文件元数据，前端据此渲染文件列表并发起下载请求
        for file_path in abs_path.rglob("*"):
            if file_path.is_file():
                stat = file_path.stat()
                files.append(
                    {
                        "name": file_path.name,
                        "type": "file",
                        "path": str(file_path),
                        "size": stat.st_size,
                        "mtime": stat.st_mtime,
                    }
                )

    except Exception as e:
        print(f"[ERROR] 遍历文件失败: {e}")
        return {"error": str(e)}

    # 最新生成的文件排在前面，方便用户优先看到本次任务产物
    files.sort(key=lambda x: x.get("mtime", 0), reverse=True)
    print(f"[DEBUG] 找到 {len(files)} 个文件")
    return {"files": files}


async def stream_events(websocket, queue, thread_id):
    stream = queue.events(thread_id)
    cursor = websocket.query_params.get("after")
    if not cursor or not re.fullmatch(r"[0-9]+-[0-9]+", cursor):
        latest = await queue.client.xrevrange(stream, count=1)
        cursor = latest[0][0] if latest else "0-0"
    await websocket.accept()
    await websocket.send_json({"type": "cursor", "event_id": cursor})
    receive = asyncio.create_task(websocket.receive_text())
    try:
        while True:
            if receive.done():
                receive.result()
                await websocket.send_json({"type": "pong"})
                receive = asyncio.create_task(websocket.receive_text())
            batches = await queue.client.xread({stream: cursor}, block=500, count=64)
            for _, events in batches:
                for cursor, fields in events:
                    payload = json.loads(fields["payload"])
                    if "timestamp" not in payload:
                        millis = int(cursor.split("-")[0])
                        payload["timestamp"] = datetime.fromtimestamp(millis / 1000).isoformat()
                    await websocket.send_json({**payload, "event_id": cursor})
    except WebSocketDisconnect:
        pass
    finally:
        receive.cancel()
        await asyncio.gather(receive, return_exceptions=True)


@app.websocket("/ws/{thread_id}")
async def websocket_endpoint(websocket: WebSocket, thread_id: str):
    """
    WebSocket 实时通讯核心接口 (Real-time Communication)。

    连接建立后，ConnectionManager 会用 thread_id 保存 WebSocket。monitor 后续
    发送事件时只需要按 thread_id 查找连接，就能把进度推给对应页面。循环中的
    receive_text 用于接收前端心跳，避免连接空闲断开。
    """
    print(f"会话向我们发起了请求，要求建立连接：{thread_id} 对应：{websocket}")

    if app.state.queue:
        return await stream_events(websocket, app.state.queue, thread_id)

    # 连接建立后立即按 thread_id 注册，monitor 后续才能把事件定向推给当前页面
    await manager.connect(websocket, thread_id)

    try:
        while True:
            # 前端通常发送 ping 心跳；服务端回复 pong，顺便维持连接活跃
            data = await websocket.receive_text()
            await websocket.send_json(
                {"type": "pong", "message": f"服务端已收到: {data}"}
            )

    except WebSocketDisconnect:
        # 只移除当前 WebSocket 实例，避免旧连接断开时误删同 thread_id 的新连接
        manager.disconnect(websocket, thread_id)
        print(f"[WebSocket] 客户端已断开: {thread_id}")

    except Exception as e:
        print(f"[WebSocket] 连接异常: {e}")
        manager.disconnect(websocket, thread_id)


if __name__ == "__main__":
    # [v0 原实现] uvicorn.run("api.server:app", host="0.0.0.0", port=8000, reload=True)
    # 原写法只适合在 app/ 目录下启动；从仓库根启动会找不到模块。
    settings = get_settings()
    uvicorn.run(
        "app.api.server:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
