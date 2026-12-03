"""EH-RAG Live Service Lab — independent Streamlit entry point.
Run in existing Compose app image, with its existing env, network and volumes.
No new model, database schema, app.py change or dependency is required.
Live queries use benchmark_inference.infer; animation is a post-result replay.

docker compose run --rm --no-deps `
    --publish "127.0.0.1:8502:8501" `
    --volume "$($PWD.Path)/demo.py:/app/demo.py:ro" `
    app streamlit run demo.py `
    --server.address=0.0.0.0 `
    --server.port=8501 `
    --browser.gatherUsageStats=false

Sau đó truy cập http://localhost:8502 trong trình duyệt.

"""
from __future__ import annotations

import html
import logging
import time
import uuid
import sys
import math
import os
import base64
import hashlib
import subprocess
from pathlib import Path

import numpy as np

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import streamlit as st
import streamlit.components.v1 as components

from rag_engine.benchmark_inference import infer
from rag_engine.config import (
    CHAT_MODEL,
    EMBED_MODEL,
    RAG_MIN_RELEVANCE,
    SQLITE_PATH,
)
from rag_engine.ollama import ready
from rag_engine import retrieval as retrieval_engine
from rag_engine import benchmark_inference as inference_engine
from rag_engine.documents import authorized_chunks, list_docs, extract_file, _chunk_pages
from rag_engine.config import KNOWLEDGE_DIR


# ============================================================
# CONFIGURATION
# ============================================================

LOG = logging.getLogger(__name__)

METHODS = {
    "lexical": "Lexical RAG — Baseline",
    "dense": "Dense-only RAG — Baseline",
    "standard_hybrid": "Standard Hybrid — Ablation",
    "hybrid": "EH-RAG — Ours",
    "no_gate": "EH-RAG w/o Gate — Ablation",
}

SHORT = {
    "lexical": "Lexical RAG",
    "dense": "Dense-only RAG",
    "standard_hybrid": "Standard Hybrid",
    "hybrid": "EH-RAG",
    "no_gate": "EH-RAG w/o Gate",
}

STATUS = {
    "pending": "Chờ tiếp nhận",
    "in_progress": "Đang xử lý",
    "resolved": "Đã giải quyết",
}

SAMPLES = {
    "Tự nhập câu hỏi": "",
    "Chính sách đổi trả": (
        "Sản phẩm bị lỗi thì điều kiện đổi trả là gì?"
    ),
    "Chính sách bảo hành": (
        "Công ty có chính sách bảo hành như thế nào?"
    ),
    "Xác minh đơn hàng": (
        "Đơn hàng của tôi đang ở đâu?"
    ),
    "Ngoài phạm vi": (
        "Công ty có dịch vụ đặt vé máy bay quốc tế không?"
    ),
    "Chào hỏi": "Xin chào",
    "Kiểm tra phạm vi nội bộ": "Ai phê duyệt đề nghị làm thêm giờ của nhân viên?",
    "Bảo hành tiêu chuẩn": "Thiết bị tiêu chuẩn được bảo hành bao nhiêu tháng?",
}

# Thời gian hoạt ảnh minh họa, không phải độ trễ backend.
STEP_SEC = 0.9
TRANSFER_SEC = 2.0
REFRESH_SEC = 0.4

MAX_HISTORY = 200
MAX_BATCH = 10


# ============================================================
# STYLE
# ============================================================

CSS = """
<style>

.block-container {
    max-width: 1800px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

[data-testid="stHeader"] {
    background: transparent;
}

.hero {
    background: linear-gradient(
        115deg,
        #0f172a,
        #164e63 65%,
        #0f766e
    );
    color: white;
    border-radius: 20px;
    padding: 25px 32px;
    margin-bottom: 18px;
    box-shadow: 0 8px 28px #0f172a25;
}

.hero .eyebrow {
    color: #5eead4;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
}

.hero h1 {
    color: white;
    font-size: 34px;
    margin: 8px 0;
}

.hero p {
    color: #cbd5e1;
    font-size: 14px;
    margin: 0;
}

.panelhead {
    background: linear-gradient(
        120deg,
        #0e7490,
        #0891b2
    );
    color: white;
    padding: 18px 22px;
    border-radius: 14px;
    margin-bottom: 16px;
}

.panelhead.staff {
    background: linear-gradient(
        120deg,
        #b45309,
        #d97706
    );
}

.panelhead b {
    display: block;
    font-size: 23px;
    margin-bottom: 4px;
}

.panelhead span {
    font-size: 12px;
    opacity: .9;
}

.waiting {
    border: 2px dashed #94a3b8;
    border-radius: 16px;
    text-align: center;
    padding: 45px 15px;
    margin: 15px 0;
}

.waiting .symbol {
    font-size: 48px;
    margin-bottom: 10px;
    animation: waitingPulse 1.4s infinite alternate;
}

.waiting h3 {
    margin: 4px;
}

.waiting p {
    opacity: .7;
    font-size: 13px;
}

@keyframes waitingPulse {
    from {opacity: .3;}
    to {opacity: 1;}
}

.ticket-new {
    background: #fffbeb;
    color: #92400e;
    border: 1px solid #f59e0b;
    border-left: 5px solid #f59e0b;
    padding: 12px 16px;
    border-radius: 10px;
    margin-bottom: 12px;
    animation: ticketAppear .6s ease-out;
}

@keyframes ticketAppear {
    from {
        opacity: 0;
        transform: translateX(-18px);
    }

    to {
        opacity: 1;
        transform: translateX(0);
    }
}

[data-testid="stMetric"] {
    border: 1px solid #94a3b844;
    border-radius: 12px;
    padding: 10px 14px;
}

[data-testid="stMetricValue"] {
    font-size: 1.8rem;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px;
}

[data-testid="stChatMessage"] {
    border-radius: 12px;
}

.stButton > button,
.stFormSubmitButton > button {
    border-radius: 9px;
    font-weight: 600;
}

footer {
    visibility: hidden;
}

</style>
"""


# ============================================================
# UTILITIES
# ============================================================

def esc(value):
    return html.escape(str(value), quote=True)


def now_text():
    return datetime.now().strftime("%H:%M:%S")


@st.cache_resource
def pool():
    """
    Chỉ thực hiện một tác vụ inference cùng lúc trong demo.
    Không tạo thêm Ollama server hoặc tải lại model.
    """
    return ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix="ehrag-demo",
    )


@st.cache_data(ttl=15, show_spinner=False)
def model_health():
    return ready()


def state_init():
    defaults = {
        "job": None,
        "pending_query": None,
        "playback": None,
        "records": [],
        "tickets": {},
        "failure": None,
        "method": "hybrid",
        "demo_question": "",
        "request_count": 0,
        "queue": [],
        "feedback": {},
        "page": "Live Service",
        "lab_job": None,
        "lab_kind": None,
        "comparison": [],
        "sandbox_result": None,
        "animation_speed": 1.0,
        "mail_seconds": 3.5,
        "sound_enabled": False,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_sample():
    sample = st.session_state.sample

    if SAMPLES[sample]:
        st.session_state.demo_question = SAMPLES[sample]


# ============================================================
# REAL BACKEND INFERENCE
# ============================================================

def run_query(method, question, customer="Khách 01", simulate_error=False):
    """Read-only customer inference. Fault injection is explicitly labelled."""
    question = question.strip()
    if method not in METHODS or not 1 <= len(question) <= 3000:
        raise ValueError("Yêu cầu không hợp lệ.")
    started = time.monotonic()
    trace = RetrievalTrace(method)
    prior = sys.getprofile()
    try:
        if simulate_error:
            result = dict(answer="Dịch vụ AI tạm thời chưa sẵn sàng. Nhân viên sẽ hỗ trợ.",
                          hits=[], meta={"service_error": True}, handoff=True,
                          reason="Giả lập lỗi Ollama trong phiên demo; không gọi mô hình.",
                          evidence_score=0., error="SimulatedOllamaUnavailable")
        else:
            sys.setprofile(trace)
            result = infer(question, "user", method, False)
            if result.get("handoff") is None:
                raise RuntimeError("Missing routing result")
            if any(h.get("audience") != "customer" for h in result.get("hits") or []):
                raise PermissionError("Unauthorized source")
    except Exception as exc:
        LOG.exception("Demo inference failed: %s", method)
        result = dict(answer="Hệ thống AI chưa thể xử lý. Nhân viên sẽ hỗ trợ.",
                      hits=[], meta={"service_error": True}, handoff=True,
                      reason="Lỗi dịch vụ AI hoặc không xác minh được phạm vi truy xuất.",
                      evidence_score=0., error=type(exc).__name__)
    finally:
        sys.setprofile(prior)
    latency = time.monotonic() - started
    diagnostics = {} if result.get("error") else trace.data
    return dict(id=uuid.uuid4().hex, method=method, question=question,
                customer=customer, result=result, latency=latency,
                ticket="TK-"+uuid.uuid4().hex[:8].upper() if result["handoff"] else None,
                timestamp=now_text(), simulated=simulate_error, trace=diagnostics)



# ============================================================
# ARCHITECTURE DEFINITION
# ============================================================

def architecture(method):
    """
    Định nghĩa sơ đồ riêng cho từng kiến trúc.
    """

    rows = [
        (
            "query",
            ["Customer Query"],
        ),
        (
            "guard",
            ["Access Control / Personal Verification"],
        ),
    ]

    if method == "lexical":

        rows += [
            (
                "retrieve",
                ["BM25 Retrieval"],
            ),
            (
                "rank",
                ["Lexical Ranking + Coverage"],
            ),
        ]

    elif method == "dense":

        rows += [
            (
                "retrieve",
                ["BGE-M3 Embedding"],
            ),
            (
                "rank",
                ["Cosine Similarity Ranking"],
            ),
        ]

    elif method == "standard_hybrid":

        rows += [
            (
                "retrieve",
                [
                    "BM25 Retrieval",
                    "BGE-M3 Retrieval",
                ],
            ),
            (
                "rank",
                ["Reciprocal Rank Fusion"],
            ),
        ]

    else:

        rows += [
            (
                "retrieve",
                [
                    "BM25 Retrieval",
                    "BGE-M3 Retrieval",
                ],
            ),
            (
                "rank",
                ["RRF + Evidence Reranking"],
            ),
        ]

    if method != "no_gate":

        rows.append(
            (
                "gate1",
                ["Evidence Gate — Generation"],
            )
        )

    rows += [
        (
            "generate",
            [f"{CHAT_MODEL} — Generation"],
        ),
        (
            "validate",
            ["JSON / Citation Validation"],
        ),
    ]

    if method != "no_gate":

        rows.append(
            (
                "gate2",
                [
                    "Evidence Gate — "
                    f"Threshold {RAG_MIN_RELEVANCE:.2f}"
                ],
            )
        )

    else:

        rows.append(
            (
                "gate2",
                ["Routing — Without Evidence Gate"],
            )
        )

    rows.append(
        (
            "output",
            [
                "AI Response",
                "Human Handoff",
            ],
        )
    )

    return rows


STAGE_LABELS = {
    "query": "Tiếp nhận câu hỏi",
    "guard": "Kiểm tra quyền và yêu cầu xác minh",
    "retrieve": "Truy xuất tài liệu",
    "rank": "Xếp hạng bằng chứng",
    "gate1": "Kiểm tra ngưỡng sinh câu trả lời",
    "generate": "Sinh câu trả lời",
    "validate": "Kiểm tra đầu ra và trích dẫn",
    "gate2": "Quyết định định tuyến",
    "output": "Xuất kết quả",
}


def replay_route(record):
    """
    Xây dựng đường đi minh họa sau khi backend đã xử lý xong.
    Không theo dõi thời gian thực của từng phép tính.
    """

    result = record["result"]
    method = record["method"]
    meta = result.get("meta") or {}

    # Chuyển tiếp sớm hoặc chào hỏi.
    if (
        meta.get("smalltalk")
        or meta.get("personal_verification")
        or result.get("error")
    ):
        return [
            "query",
            "guard",
            "output",
        ]

    route = [
        "query",
        "guard",
        "retrieve",
        "rank",
    ]

    if method != "no_gate":
        route.append("gate1")

    hits = result.get("hits") or []

    evidence = float(
        result.get("evidence_score") or 0.0
    )

    can_generate = bool(hits) and (
        method == "no_gate"
        or evidence >= 0.24
    )

    if can_generate:
        route.extend([
            "generate",
            "validate",
        ])

    route.extend([
        "gate2",
        "output",
    ])

    return route


def playback_state(record, started):
    route = replay_route(record)

    elapsed = max(
        0.0,
        time.monotonic() - started,
    )

    flow_duration = (
        len(route) * record.get("step_sec", STEP_SEC)
    )

    stage = min(
        len(route) - 1,
        int(elapsed / record.get("step_sec", STEP_SEC)),
    )

    has_ticket = bool(record["ticket"])

    flight = (
        has_ticket
        and flow_duration <= elapsed
        < flow_duration + record.get("transfer_sec", TRANSFER_SEC)
    )

    total_duration = flow_duration + (
        record.get("transfer_sec", TRANSFER_SEC) if has_ticket else 0.0
    )

    done = elapsed >= total_duration

    fraction = 0.0

    if flight:
        fraction = (
            elapsed - flow_duration
        ) / record.get("transfer_sec", TRANSFER_SEC)

    return {
        "route": route,
        "stage": stage,
        "flight": flight,
        "fraction": fraction,
        "done": done,
    }


# ============================================================
# SVG / HTML RENDERING
# ============================================================

def frame_html(svg):
    return f"""
    <!DOCTYPE html>

    <html>
        <head>
            <meta charset="utf-8">

            <style>

                html, body {{
                    margin: 0;
                    padding: 0;
                    background: transparent;
                    overflow: hidden;
                    font-family: system-ui, sans-serif;
                    height: 100%;
                }}

                svg {{
                    display: block;
                    width: 100%;
                    height: 100%;
                }}

                .pulse {{
                    animation: pulse .7s
                        ease-in-out infinite alternate;
                }}

                @keyframes pulse {{
                    from {{
                        opacity: .2;
                    }}

                    to {{
                        opacity: .6;
                    }}
                }}

            </style>
        </head>

        <body>
            {svg}
        </body>
    </html>
    """


def pipeline_svg(
    method,
    route=None,
    stage=-1,
    handoff=False,
    done=False,
):
    rows = architecture(method)

    route = route or []

    visited = (
        set(route[:stage + 1])
        if stage >= 0
        else set()
    )

    active = (
        route[stage]
        if route
        and 0 <= stage < len(route)
        and not done
        else None
    )

    width = 680
    row_height = 60
    node_height = 39

    height = (
        len(rows) * row_height + 15
    )

    ymap = {
        key: 15 + i * row_height
        for i, (key, _) in enumerate(rows)
    }

    rowmap = dict(rows)

    parts = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {width} {height}">'
        ),
        (
            f'<rect x="1" y="1" width="{width - 2}" '
            f'height="{height - 2}" rx="17" '
            'fill="#f8fafc" stroke="#cbd5e1"/>'
        ),
    ]

    def centers(key):

        labels = rowmap[key]

        if key == "output":
            return [
                490 if handoff else 190
            ]

        if len(labels) == 2:
            return [190, 490]

        return [340]

    def append_edge(
        path,
        color,
        thickness=2,
        animated=False,
        dashed=False,
    ):

        dash = (
            'stroke-dasharray="7 5"'
            if dashed
            else ""
        )

        parts.append(
            f'<path d="{path}" fill="none" '
            f'stroke="{color}" '
            f'stroke-width="{thickness}" '
            f'{dash} '
            'stroke-linecap="round" '
            'stroke-linejoin="round"/>'
        )

        if animated:

            parts.append(
                f"""
                <circle r="6"
                        fill="{color}"
                        stroke="white"
                        stroke-width="2">

                    <animateMotion
                        dur=".8s"
                        path="{path}"
                        repeatCount="indefinite"
                    />

                </circle>
                """
            )

    # --------------------------------------------------------
    # Các đường dẫn mặc định của toàn bộ kiến trúc
    # --------------------------------------------------------

    for i in range(1, len(rows)):

        prev_key, prev_labels = rows[i - 1]
        key, labels = rows[i]

        py = ymap[prev_key] + node_height
        y = ymap[key]

        prev_x = (
            [190, 490]
            if len(prev_labels) == 2
            else [340]
        )

        next_x = (
            [190, 490]
            if len(labels) == 2
            else [340]
        )

        for a in prev_x:
            for b in next_x:

                path = (
                    f"M{a} {py} "
                    f"V{py + 10} "
                    f"H{b} "
                    f"V{y}"
                )

                append_edge(
                    path,
                    "#cbd5e1",
                    1.6,
                )

    # --------------------------------------------------------
    # Đường dẫn thực tế được sử dụng trong replay
    # --------------------------------------------------------

    visible_route = route[:stage + 1]

    for a, b in zip(
        visible_route,
        visible_route[1:],
    ):

        ay = ymap[a] + node_height
        by = ymap[b]

        color = (
            "#d97706"
            if b == "output" and handoff
            else "#0d9488"
        )

        is_active = (
            b == active
        )

        # Nhánh bỏ qua một hoặc nhiều giai đoạn.
        skipped = (
            ymap[b] - ymap[a]
            > row_height
        )

        if skipped:

            target = centers(b)[0]

            edge_x = (
                25
                if b == "output" and not handoff
                else width - 25
            )

            path = (
                f"M340 {ay} "
                f"V{ay + 9} "
                f"H{edge_x} "
                f"V{by - 9} "
                f"H{target} "
                f"V{by}"
            )

            append_edge(
                path,
                color,
                3,
                animated=is_active,
                dashed=True,
            )

        else:

            for x1 in centers(a):
                for x2 in centers(b):

                    path = (
                        f"M{x1} {ay} "
                        f"V{ay + 10} "
                        f"H{x2} "
                        f"V{by}"
                    )

                    branch_color = ("#0891b2" if b == "retrieve" and x2 == 190 else
                                    "#8b5cf6" if b == "retrieve" and x2 == 490 else
                                    "#0891b2" if a == "retrieve" and x1 == 190 else
                                    "#8b5cf6" if a == "retrieve" and x1 == 490 else color)
                    append_edge(path, branch_color, 3, animated=is_active)

    # --------------------------------------------------------
    # Các node của kiến trúc
    # --------------------------------------------------------

    for key, labels in rows:

        y = ymap[key]

        for i, label in enumerate(labels):

            cx = (
                340
                if len(labels) == 1
                else [190, 490][i]
            )

            node_width = (
                410
                if len(labels) == 1
                else 245
            )

            x = cx - node_width / 2

            selected = key in visited

            if key == "output":
                selected = (
                    selected
                    and bool(i) == bool(handoff)
                )

            is_active = (
                key == active
                and selected
            )

            color = (
                "#d97706"
                if key == "output" and i == 1
                else "#0d9488"
            )

            if selected:

                fill = (
                    "#fef3c7"
                    if key == "output" and i == 1
                    else "#ccfbf1"
                )

                stroke = color
                stroke_width = 2

            else:

                fill = "#ffffff"
                stroke = "#cbd5e1"
                stroke_width = 1.2

            if is_active:

                parts.append(
                    f"""
                    <rect
                        class="pulse"
                        x="{x - 5}"
                        y="{y - 5}"
                        width="{node_width + 10}"
                        height="{node_height + 10}"
                        rx="12"
                        fill="{color}"
                        opacity=".25"
                    />
                    """
                )
            node_id = (
                "ehrag-handoff-origin"
                if key == "output" and i == 1
                else f"ehrag-node-{key}-{i}"
            )
            parts.append(
                f"""
                <rect
                    id="{node_id}"
                    x="{x}"
                    y="{y}"
                    width="{node_width}"
                    height="{node_height}"
                    rx="9"
                    fill="{fill}"
                    stroke="{stroke}"
                    stroke-width="{stroke_width}"
                />
                """
            )

            parts.append(
                f"""
                <text
                    x="{cx}"
                    y="{y + 24}"
                    text-anchor="middle"
                    font-size="13.5"
                    font-weight="{700 if selected else 500}"
                    fill="#1e293b"
                >
                    {esc(label)}
                </text>
                """
            )

            if selected:

                parts.append(
                    f"""
                    <circle
                        cx="{x + 12}"
                        cy="{y + node_height / 2}"
                        r="4"
                        fill="{color}"
                    />
                    """
                )

    parts.append("</svg>")

    return frame_html(
        "".join(parts)
    )


# ============================================================
# ANIMATED BRIDGE: AI -> HUMAN
# ============================================================

def bridge_svg(*args, **kwargs):
    """Legacy helper; live workspace uses the page-level mail overlay."""
    return ""



# ============================================================
# DEMO TICKET MANAGEMENT
# ============================================================

def create_ticket(record):
    """
    Tạo phiếu riêng trong phiên demo sau khi hoạt ảnh kết thúc.
    Không truy cập phiếu hỗ trợ của ứng dụng chính.
    """

    ticket_id = record["ticket"]

    if not ticket_id:
        return

    if ticket_id in st.session_state.tickets:
        return

    result = record["result"]

    st.session_state.tickets[ticket_id] = {
        "id": ticket_id,
        "request_id": record["id"],
        "customer": record.get("customer", "Khách 01"),
        "created_mono": time.monotonic(),
        "accepted_mono": None,
        "resolved_mono": None,
        "simulated": record.get("simulated", False),
        "question": record["question"],
        "method": record["method"],
        "reason": (
            result.get("reason")
            or "Cần nhân viên hỗ trợ."
        ),
        "ai_answer": result.get("answer", ""),
        "sources": result.get("hits") or [],
        "status": "pending",
        "created_at": now_text(),
        "accepted_at": None,
        "resolved_at": None,
        "staff_reply": "",
    }


def accept_ticket(ticket_id):

    ticket = st.session_state.tickets.get(
        ticket_id
    )

    if not ticket:
        return

    if ticket["status"] != "pending":
        return

    ticket["status"] = "in_progress"
    ticket["accepted_at"] = now_text()
    ticket["accepted_mono"] = time.monotonic()


def resolve_ticket(ticket_id, reply):

    ticket = st.session_state.tickets.get(
        ticket_id
    )

    if not ticket:
        return False

    if ticket["status"] != "in_progress":
        return False

    reply = reply.strip()

    if not reply:
        return False

    ticket["staff_reply"] = reply
    ticket["status"] = "resolved"
    ticket["resolved_at"] = now_text()
    ticket["resolved_mono"] = time.monotonic()

    return True


# ============================================================
# BACKGROUND PROCESSING / PLAYBACK
# ============================================================

def advance():

    ss = st.session_state

    # Backend đã xử lý xong.
    if (
        ss.job is not None
        and ss.job.done()
    ):

        try:

            record = ss.job.result()
            record["step_sec"] = STEP_SEC / ss.animation_speed
            record["transfer_sec"] = ss.mail_seconds

            ss.playback = {
                "record": record,
                "started": time.monotonic(),
            }

        except Exception:

            LOG.exception(
                "Demo background worker failed"
            )

            ss.failure = (
                "Không hoàn thành được yêu cầu. "
                "Kiểm tra log Docker và Ollama."
            )

        finally:

            ss.job = None
            ss.pending_query = None
        if ss.playback is None:
            return True

    # Kiểm tra hoạt ảnh đã kết thúc chưa.
    if ss.playback is not None:

        playback = ss.playback

        record = playback["record"]

        state = playback_state(
            record,
            playback["started"],
        )

        if state["done"]:

            # Phiếu chỉ xuất hiện bên nhân viên
            # sau khi hiệu ứng chuyển tiếp kết thúc.
            if record["ticket"]:
                create_ticket(record)

            ss.records = (
                [record] + ss.records
            )[:MAX_HISTORY]

            ss.request_count += 1

            ss.playback = None

            return True

    return False


# ============================================================
# REAL EVIDENCE INSPECTOR
# ============================================================

def inspector(record):

    result = record["result"]

    hits = result.get("hits") or []

    meta = result.get("meta") or {}

    evidence = float(
        result.get("evidence_score") or 0.0
    )

    a, b, c = st.columns(3)

    a.metric(
        "Evidence Score",
        f"{evidence:.4f}"
        if hits
        else "—",
    )

    b.metric(
        "Số nguồn",
        len(hits),
    )

    c.metric(
        "Thời gian xử lý",
        f"{record['latency']:.2f} s",
    )

    if hits:

        st.progress(
            max(
                0.0,
                min(1.0, evidence),
            )
        )

    st.caption(
        "Dữ liệu của truy vấn đang xem; độ trễ gồm chi phí chẩn đoán. "
        "Evidence Score không phải xác suất "
        "câu trả lời đúng."
    )

    if not hits:

        st.info(
            "Không có nguồn truy xuất được trả về "
            "cho yêu cầu này."
        )

        return

    cited_ids = set(
        meta.get("cited_ids") or []
    )

    rows = []

    for i, hit in enumerate(hits, 1):

        similarity = hit.get(
            "similarity"
        )

        semantic_score = None

        if (
            similarity is not None
            and record["method"] != "lexical"
        ):

            semantic_score = round(
                max(
                    0.0,
                    min(
                        1.0,
                        (
                            float(similarity) - 0.30
                        ) / 0.43,
                    ),
                ),
                4,
            )

        rows.append({
            "Top": i,
            "Nguồn": hit.get("title", ""),
            "Trang": hit.get("page"),
            "Lexical C": (
                hit.get("lexical_coverage")
                if record["method"] != "dense"
                else None
            ),
            "Cosine": (
                similarity
                if record["method"] != "lexical"
                else None
            ),
            "Semantic S": semantic_score,
            "Evidence E": hit.get(
                "evidence_score"
            ),
            "Trích dẫn": (
                "Có"
                if i in cited_ids
                else "Không"
            ),
        })

    st.dataframe(
        rows,
        hide_index=True,
        use_container_width=True,
    )

    for i, hit in enumerate(hits, 1):

        cited = (
            " · Được trích dẫn"
            if i in cited_ids
            else ""
        )

        title = (
            f"#{i} · "
            f"Trang {hit.get('page', '?')} · "
            f"{hit.get('section', 'Nguồn')}"
            f"{cited}"
        )

        with st.expander(title):

            st.caption(
                hit.get("title", "")
            )

            st.text(
                hit.get("text", "")[:1600]
            )


# ============================================================
# CUSTOMER RESULT
# ============================================================

def customer_result(
    record,
    show_inspector=True,
):

    result = record["result"]

    with st.container(border=True):

        st.caption(
            f"{record.get('customer', 'Khách 01')} · {record['timestamp']} · "
            f"{SHORT[record['method']]}"
        )

        with st.chat_message("user"):

            st.write(
                record["question"]
            )

        with st.chat_message("assistant"):

            if result["handoff"]:

                st.warning(
                    "Yêu cầu được chuyển "
                    "đến nhân viên hỗ trợ."
                )

            else:

                st.success(
                    "AI xử lý trực tiếp."
                )

            st.write(
                result.get("answer", "")
            )

            if result.get("reason"):

                st.caption(
                    "Lý do: "
                    + result["reason"]
                )

            if result.get("error"):

                st.caption(
                    "Lỗi backend: "
                    + str(result["error"])
                )

        # Hiển thị trạng thái của phiếu
        # và phản hồi trực tiếp từ nhân viên.
        ticket_id = record.get("ticket")

        if ticket_id:

            ticket = (
                st.session_state.tickets.get(
                    ticket_id
                )
            )

            if ticket:

                status = ticket["status"]

                st.caption(
                    f"Phiếu {ticket_id} · "
                    f"{STATUS[status]}"
                )

                if status == "pending":

                    st.info(
                        "Đang chờ nhân viên tiếp nhận..."
                    )

                elif status == "in_progress":

                    st.info(
                        "Nhân viên đang xử lý yêu cầu..."
                    )

                elif status == "resolved":

                    with st.chat_message(
                        "assistant",
                        avatar="👨‍💻",
                    ):

                        st.markdown(
                            "**Nhân viên hỗ trợ**"
                        )

                        st.write(
                            ticket["staff_reply"]
                        )

                        st.success(
                            "Yêu cầu đã được giải quyết."
                        )

        if record.get("simulated"):
            st.caption("Tình huống giả lập lỗi; không có inference thật.")
        if (not result["handoff"] or (ticket_id and st.session_state.tickets.get(ticket_id, {}).get("status") == "resolved")):
            rating_widget(record)
        if show_inspector:

            with st.expander(
                "Chi tiết bằng chứng truy xuất",
                expanded=False,
            ):

                inspector(record)


# ============================================================
# STAFF WORKSPACE
# ============================================================

def ticket_cards():

    tickets = list(
        st.session_state.tickets.values()
    )

    tickets.reverse()

    counts = {
        status: sum(
            t["status"] == status
            for t in tickets
        )
        for status in STATUS
    }

    cols = st.columns(3)

    cols[0].metric(
        "Chờ tiếp nhận",
        counts["pending"],
    )

    cols[1].metric(
        "Đang xử lý",
        counts["in_progress"],
    )

    cols[2].metric(
        "Hoàn thành",
        counts["resolved"],
    )

    if not tickets:

        st.markdown(
            """
            <div class="waiting">
                <div class="symbol">📨</div>
                <h3>Đang chờ yêu cầu</h3>
                <p>
                    Phiếu hỗ trợ từ AI sẽ xuất hiện
                    tại đây sau khi được chuyển tiếp.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        return

    # Ưu tiên phiếu chưa giải quyết.
    order = {
        "pending": 0,
        "in_progress": 1,
        "resolved": 2,
    }

    tickets.sort(
        key=lambda x: order[x["status"]]
    )
    render_kanban(tickets)
    filter_status = st.radio("Lọc phiếu", ["Tất cả", "Chưa hoàn thành", "Đã hoàn thành"], horizontal=True, key="staff_filter", disabled=is_busy())
    if filter_status == "Chưa hoàn thành": tickets = [t for t in tickets if t["status"] != "resolved"]
    elif filter_status == "Đã hoàn thành": tickets = [t for t in tickets if t["status"] == "resolved"]

    for ticket in tickets:

        tid = ticket["id"]
        status = ticket["status"]

        with st.container(border=True):

            if status == "pending":

                st.markdown(
                    f"""
                    <div class="ticket-new">
                        <b>📨 YÊU CẦU MỚI</b><br>
                        {esc(tid)} ·
                        {esc(ticket["created_at"])}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            elif status == "in_progress":

                st.info(
                    f"{tid} · Đang xử lý"
                )

            else:

                st.success(
                    f"{tid} · Đã hoàn thành"
                )

            st.caption(
                ticket.get("customer", "Khách 01") + " · Kiến trúc: "
                + SHORT[ticket["method"]]
            )

            st.markdown(
                "**Yêu cầu khách hàng**"
            )

            st.write(
                ticket["question"]
            )

            st.markdown(
                "**Lý do chuyển tiếp**"
            )

            st.write(
                ticket["reason"]
            )

            with st.expander(
                "Thông tin AI và nguồn tham khảo"
            ):

                st.write(
                    ticket["ai_answer"]
                )

                for source in ticket["sources"]:

                    st.caption(
                        f"{source.get('title', '')}"
                        " · Trang "
                        f"{source.get('page', '?')}"
                    )

                    st.text(
                        source.get(
                            "text", ""
                        )[:800]
                    )

            # --------------------------------------------
            # Nhân viên tiếp nhận phiếu
            # --------------------------------------------

            if status == "pending":

                accepted = st.button(
                    "Tiếp nhận yêu cầu",
                    key=f"accept_{tid}",
                    disabled=is_busy(),
                    type="primary",
                    use_container_width=True,
                )

                if accepted:

                    accept_ticket(tid)

                    st.rerun()

            # --------------------------------------------
            # Nhân viên trả lời và hoàn thành phiếu
            # --------------------------------------------

            elif status == "in_progress":

                st.caption(
                    "Tiếp nhận lúc "
                    + str(ticket["accepted_at"])
                )

                flight = st.session_state.get("return_flight")

                is_sending = bool(
                    flight and flight["ticket_id"] == tid
                )

                if is_sending:

                    st.info("✉️ Đang chuyển phản hồi đến khách hàng...")

                with st.form(f"reply_form_{tid}"):

                    reply = st.text_area(
                        "Phản hồi khách hàng",
                        key=f"reply_{tid}",
                        height=110,
                        max_chars=10000,
                        placeholder="Nhập nội dung hỗ trợ...",
                        disabled=is_busy(),
                    )

                    # Vị trí xuất phát của bức thư phản hồi.
                    st.markdown(
                        f'<div id="ehrag-reply-{esc(tid)}" style="height:1px"></div>',
                        unsafe_allow_html=True,
                    )

                    sent = st.form_submit_button(
                        "Gửi phản hồi & hoàn thành",
                        type="primary",
                        use_container_width=True,
                        disabled=is_busy(),
                    )

                if sent:

                    if not reply.strip():

                        st.warning(
                            "Vui lòng nhập nội dung phản hồi."
                        )

                    else:

                        # Chưa gọi resolve_ticket tại đây.
                        # Chỉ hoàn thành sau khi thư bay tới khách hàng.
                        st.session_state.return_flight = {
                            "id": uuid.uuid4().hex,
                            "ticket_id": tid,
                            "reply": reply.strip(),
                            "started": time.monotonic(),
                            "duration": st.session_state.mail_seconds,
                        }

                        st.rerun()

            # --------------------------------------------
            # Phiếu đã hoàn thành
            # --------------------------------------------

            elif status == "resolved":

                st.markdown(
                    "**Phản hồi đã gửi**"
                )

                st.write(
                    ticket["staff_reply"]
                )

                st.caption(
                    "Hoàn thành lúc "
                    + str(
                        ticket["resolved_at"]
                    )
                )


# ============================================================
# COMPACT SPLIT-SCREEN LAYOUT
# ============================================================

import json


TRANSFER_SEC = 3.5
RETURN_SEC = 3.5
REFRESH_SEC = 0.3

PANEL_HEIGHT = 550
DIAGRAM_HEIGHT = 390


LAYOUT_CSS = """
<style>

.block-container {
    max-width: 1900px !important;
    padding-top: .7rem !important;
    padding-bottom: .5rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}

.hero {
    padding: 12px 20px !important;
    margin-bottom: 8px !important;
    border-radius: 13px !important;
}

.hero h1 {
    font-size: 24px !important;
    margin: 4px 0 !important;
}

.hero .eyebrow {
    font-size: 10px !important;
}

.hero p {
    font-size: 12px !important;
}

.panelhead {
    padding: 10px 15px !important;
    margin-bottom: 5px !important;
    border-radius: 9px !important;
}

.panelhead b {
    font-size: 17px !important;
}

.panelhead span {
    font-size: 11px !important;
}

[data-testid="stVerticalBlockBorderWrapper"].st-key-demo_customer,
[data-testid="stVerticalBlockBorderWrapper"].st-key-demo_staff,
[data-testid="stVerticalBlockBorderWrapper"]:has(
    > div > .st-key-demo_customer
),
[data-testid="stVerticalBlockBorderWrapper"]:has(
    > div > .st-key-demo_staff
),
[data-testid="stVerticalBlockBorderWrapper"]:has(
    > .st-key-demo_customer
),
[data-testid="stVerticalBlockBorderWrapper"]:has(
    > .st-key-demo_staff
) {
    height: clamp(
        280px,
        calc(100dvh - 275px),
        1000px
    ) !important;

    max-height: clamp(
        280px,
        calc(100dvh - 275px),
        1000px
    ) !important;

    overflow-y: auto !important;
    overscroll-behavior-y: contain;
    border-radius: 12px !important;
    scrollbar-width: thin;
}

.st-key-demo_customer,
.st-key-demo_staff {
    min-width: 0;
    scrollbar-width: thin;
    overscroll-behavior-y: contain;
}

.st-key-demo_customer {
    scrollbar-color: #0891b2 #e2e8f0;
}

.st-key-demo_staff {
    scrollbar-color: #d97706 #e2e8f0;
}

[data-testid="stMetricValue"] {
    font-size: 1.5rem !important;
}

[data-testid="stMetric"] {
    padding: 7px 10px !important;
}

.waiting {
    padding: 28px 10px !important;
}

.waiting .symbol {
    font-size: 36px !important;
}

.ehrag-divider {
    height: 1px;
    background: #94a3b844;
    margin: 4px 0;
}

</style>
"""


# ============================================================
# TWO-WAY MAIL ANIMATION
# ============================================================

MAIL_ANIMATION_JS = r"""
<script>

(function () {

    const config = __FLIGHT_CONFIG__;

    try {

        const win = window.parent;
        const doc = win.document;

        // ----------------------------------------------------
        // Find the two independent Streamlit workspaces.
        // ----------------------------------------------------

        const customer = doc.querySelector(
            ".st-key-demo_customer"
        );

        const staff = doc.querySelector(
            ".st-key-demo_staff"
        );

        if (!customer || !staff) {
            return;
        }

        function findScroller(element) {

            let node = element;

            for (let i = 0; node && i < 6; i++) {

                const css = win.getComputedStyle(node);

                if (
                    css.overflowY === "auto" ||
                    css.overflowY === "scroll"
                ) {
                    return node;
                }

                node = node.parentElement;
            }

            return element;
        }

        const customerScroll = findScroller(customer);
        const staffScroll = findScroller(staff);

        // ----------------------------------------------------
        // Geometry helpers
        // ----------------------------------------------------

        function visibleRect(element) {

            const r = element.getBoundingClientRect();

            const left = Math.max(0, r.left);
            const top = Math.max(0, r.top);

            const right = Math.min(
                win.innerWidth,
                r.right
            );

            const bottom = Math.min(
                win.innerHeight,
                r.bottom
            );

            return {
                left,
                top,
                right,
                bottom
            };
        }

        function center(element) {

            const r = visibleRect(element);

            return {
                x: (r.left + r.right) / 2,
                y: (r.top + r.bottom) / 2
            };
        }

        function rectCenter(rect) {

            return {
                x: rect.left + rect.width / 2,
                y: rect.top + rect.height / 2
            };
        }

        // Cuộn đúng một panel, không cuộn cả trang.
        function reveal(scroller, rect) {

            const bounds = scroller.getBoundingClientRect();

            const margin = 24;

            if (rect.bottom > bounds.bottom - margin) {

                scroller.scrollTop += (
                    rect.bottom -
                    bounds.bottom +
                    margin
                );

            } else if (rect.top < bounds.top + margin) {

                scroller.scrollTop -= (
                    bounds.top -
                    rect.top +
                    margin
                );
            }
        }

        // ----------------------------------------------------
        // Locate the actual Human Handoff node inside SVG.
        // ----------------------------------------------------

        function architectureNode() {

            const frames = customer.querySelectorAll(
                "iframe"
            );

            for (const frame of frames) {

                try {

                    const innerDoc = frame.contentDocument;

                    if (!innerDoc) continue;

                    const node = innerDoc.getElementById(
                        "ehrag-handoff-origin"
                    );

                    if (node) {

                        return {
                            frame,
                            node
                        };
                    }

                } catch (_) {
                    continue;
                }
            }

            return null;
        }

        function architectureRect() {

            const item = architectureNode();

            if (!item) return null;

            const a = item.frame.getBoundingClientRect();

            const b = item.node.getBoundingClientRect();

            return {
                left: a.left + b.left,
                top: a.top + b.top,
                right: a.left + b.right,
                bottom: a.top + b.bottom,
                width: b.width,
                height: b.height
            };
        }

        // ----------------------------------------------------
        // Focus important results after replay / delivery.
        // ----------------------------------------------------

        if (
            config.focus &&
            !config.flight &&
            win.__ehragFocusId !== config.focus.id
        ) {

            let focused = false;

            if (config.focus.kind === "diagram") {

                const item = architectureNode();

                if (item) {

                    const r = item.frame.getBoundingClientRect();

                    reveal(customerScroll, r);

                    focused = true;
                }

            } else {

                const marker = doc.getElementById(
                    "ehrag-customer-result"
                );

                if (marker) {

                    reveal(
                        customerScroll,
                        marker.getBoundingClientRect()
                    );

                    focused = true;
                }

                if (config.focus.staff) {
                    staffScroll.scrollTop = 0;
                }
            }

            if (focused) {
                win.__ehragFocusId = config.focus.id;
            }
        }

        // ----------------------------------------------------
        // Remove old animation when there is no active flight.
        // ----------------------------------------------------

        if (!config.flight) {

            const old = doc.getElementById(
                "ehrag-flying-envelope"
            );

            if (old) {
                old.remove();
            }

            return;
        }

        const flight = config.flight;

        // Prevent the same animation from restarting
        // during periodic Streamlit fragment reruns.

        const existing = doc.getElementById(
            "ehrag-flying-envelope"
        );

        if (
            existing &&
            existing.dataset.flightId === flight.id
        ) {
            return;
        }

        if (existing) {
            existing.remove();
        }

        let start;
        let end;

        const forward = flight.direction === "forward";

        // ----------------------------------------------------
        // FORWARD:
        // Human Handoff node -> center of staff screen
        // ----------------------------------------------------

        if (forward) {

            let rect = architectureRect();

            // Wait for the SVG iframe to become ready.
            // The next fragment tick will try again.
            if (!rect && flight.remaining_ms > 1800) return;
            if (rect) {
                reveal(customerScroll, rect);
                rect = architectureRect();
            }
            start = rect ? rectCenter(rect) : center(customerScroll);

            end = center(staffScroll);

        // ----------------------------------------------------
        // BACKWARD:
        // Staff reply area -> center of customer screen
        // ----------------------------------------------------

        } else {

            const marker = doc.getElementById(
                "ehrag-reply-" + flight.ticket_id
            );

            if (marker) {

                reveal(
                    staffScroll,
                    marker.getBoundingClientRect()
                );

                start = rectCenter(
                    marker.getBoundingClientRect()
                );

            } else {

                start = center(staffScroll);
            }

            end = center(customerScroll);
        }

        // ----------------------------------------------------
        // Create a page-level overlay.
        // It can move freely across both scrollable panels.
        // ----------------------------------------------------

        const color = forward
            ? "#d97706"
            : "#0d9488";

        const envelope = doc.createElement("div");

        envelope.id = "ehrag-flying-envelope";

        envelope.dataset.flightId = flight.id;

        envelope.style.cssText = `
            position: fixed;
            top: 0;
            left: 0;
            width: 66px;
            height: 58px;
            z-index: 2147483646;
            pointer-events: none;
            display: flex;
            align-items: center;
            justify-content: center;
            will-change: transform, opacity;
        `;

        envelope.innerHTML = `
            <svg
                xmlns="http://www.w3.org/2000/svg"
                viewBox="0 0 66 58"
                width="66"
                height="58"
            >

                <defs>

                    <filter
                        id="mail-shadow"
                        x="-50%"
                        y="-50%"
                        width="200%"
                        height="200%"
                    >
                        <feDropShadow
                            dx="0"
                            dy="5"
                            stdDeviation="4"
                            flood-color="${color}"
                            flood-opacity=".45"
                        />
                    </filter>

                </defs>

                <rect
                    x="5"
                    y="5"
                    width="56"
                    height="46"
                    rx="11"
                    fill="${color}"
                    stroke="white"
                    stroke-width="2"
                    filter="url(#mail-shadow)"
                />

                <rect
                    x="15"
                    y="17"
                    width="36"
                    height="25"
                    rx="3"
                    fill="none"
                    stroke="white"
                    stroke-width="2.6"
                />

                <path
                    d="M15 18 L33 31 L51 18"
                    fill="none"
                    stroke="white"
                    stroke-width="2.6"
                    stroke-linejoin="round"
                />

            </svg>
        `;

        doc.body.appendChild(envelope);

        // Convert point coordinates into CSS transforms.

        function position(x, y, scale, rotation) {

            return `
                translate3d(
                    ${x - 33}px,
                    ${y - 29}px,
                    0
                )
                scale(${scale})
                rotate(${rotation}deg)
            `;
        }

        const dx = end.x - start.x;
        const dy = end.y - start.y;

        // Curved flight path crossing the two workspaces.

        const midX = start.x + dx * .5;

        const midY = Math.max(
            45,
            Math.min(start.y, end.y) - 90
        );

        const tilt = forward ? 12 : -12;

        const duration = Math.max(
            100,
            flight.remaining_ms - 120
        );

        const animation = envelope.animate(

            [
                {
                    offset: 0,

                    transform: position(
                        start.x,
                        start.y,
                        .20,
                        0
                    ),

                    opacity: 0
                },

                // Data transforms into an envelope.

                {
                    offset: .15,

                    transform: position(
                        start.x,
                        start.y - 15,
                        1.08,
                        -tilt
                    ),

                    opacity: 1
                },

                // Fly away from the source.

                {
                    offset: .35,

                    transform: position(
                        start.x + dx * .22,
                        start.y + dy * .15 - 50,
                        1.0,
                        tilt
                    ),

                    opacity: 1
                },

                // Fly across the center of the page.

                {
                    offset: .55,

                    transform: position(
                        midX,
                        midY,
                        1.15,
                        0
                    ),

                    opacity: 1
                },

                {
                    offset: .80,

                    transform: position(
                        start.x + dx * .82,
                        end.y - 35,
                        1.0,
                        -tilt / 2
                    ),

                    opacity: 1
                },

                // Arrive at the destination.

                {
                    offset: .94,

                    transform: position(
                        end.x,
                        end.y,
                        1.15,
                        0
                    ),

                    opacity: 1
                },

                // Envelope disappears before content appears.

                {
                    offset: 1,

                    transform: position(
                        end.x,
                        end.y,
                        .25,
                        0
                    ),

                    opacity: 0
                }
            ],

            {
                duration: duration,
                easing: "ease-in-out",
                fill: "forwards"
            }
        );
        animation.onfinish = () => {
            if (config.sound) {
                try {
                    const audio = win.__ehragAudio;
                    if (audio && audio.state === "running") {
                        const osc = audio.createOscillator();
                        const gain = audio.createGain();
                        osc.frequency.value = forward ? 660 : 880;
                        gain.gain.setValueAtTime(.035, audio.currentTime);
                        gain.gain.exponentialRampToValueAtTime(.001, audio.currentTime + .18);
                        osc.connect(gain); gain.connect(audio.destination);
                        osc.start(); osc.stop(audio.currentTime + .2);
                    }
                } catch (_) {}
            }
        };

    } catch (error) {

        // Animation failures must never affect
        // real inference or ticket processing.

        console.warn(
            "EH-RAG animation:",
            error
        );
    }

})();

</script>
"""


def render_mail_animation(
    flight=None,
    focus=None,
):

    config = {
        "flight": flight,
        "focus": focus,
        "sound": st.session_state.get("sound_enabled", False),
    }

    script = MAIL_ANIMATION_JS.replace(
        "__FLIGHT_CONFIG__",
        json.dumps(config),
    )

    components.html(
        script,
        height=0,
        scrolling=False,
    )


# ============================================================
# WORKSPACE STATE
# ============================================================

def extended_state_init():

    state_init()

    defaults = {
        "return_flight": None,
        "scroll_event": None,
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


def is_busy():

    ss = st.session_state

    return bool(
        ss.get("job")
        or ss.get("playback")
        or ss.get("return_flight")
        or ss.get("queue")
        or ss.get("lab_job")
    )


# ============================================================
# RETURN-FLIGHT PROCESSING
# ============================================================

def advance_return():

    ss = st.session_state

    flight = ss.get("return_flight")

    if not flight:
        return False

    elapsed = (
        time.monotonic()
        - flight["started"]
    )

    if elapsed < flight.get("duration", RETURN_SEC):
        return False

    ticket_id = flight["ticket_id"]

    # Only resolve after the reverse animation ends.

    success = resolve_ticket(
        ticket_id,
        flight["reply"],
    )

    if success:

        # Bring the corresponding conversation into view.

        matches = [
            record
            for record in ss.records
            if record.get("ticket") == ticket_id
        ]

        others = [
            record
            for record in ss.records
            if record.get("ticket") != ticket_id
        ]

        if matches:

            ss.records = matches + others

        ss.scroll_event = {
            "id": flight["id"],
            "kind": "result",
            "staff": False,
        }

    else:

        ss.failure = (
            "Không thể hoàn thành phiếu hỗ trợ."
        )

    ss.return_flight = None

    return True


# ============================================================
# CUSTOMER INPUT
# ============================================================

def customer_input(busy):

    ss = st.session_state

    st.selectbox("Khách hàng", [f"Khách {i:02d}" for i in range(1, 11)], key="customer_identity", disabled=busy)
    st.selectbox(
        "Kiến trúc xử lý",
        list(METHODS),
        format_func=METHODS.get,
        key="method",
        disabled=busy,
    )

    st.selectbox(
        "Tình huống mẫu",
        list(SAMPLES),
        key="sample",
        on_change=load_sample,
        disabled=busy,
    )

    with st.form(
        "send_query",
        clear_on_submit=False,
    ):

        question = st.text_area(
            "Tin nhắn",
            key="demo_question",
            height=80,
            max_chars=3000,
            disabled=busy,
            placeholder="Nhập câu hỏi...",
        )

        send = st.form_submit_button(
            "Gửi yêu cầu",
            type="primary",
            use_container_width=True,
            disabled=busy,
        )

    if not send:
        return

    if len(ss.records)>=MAX_HISTORY:
        st.warning("Phiên đạt giới hạn 200 yêu cầu. Làm mới để tiếp tục.")
        return

    if not question.strip():

        st.warning(
            "Vui lòng nhập câu hỏi."
        )

        return

    ss.failure = None

    ss.scroll_event = None

    ss.pending_query = {
        "question": question.strip(),
        "method": ss.method,
    }

    ss.job = pool().submit(
        run_query,
        ss.method,
        question.strip(),
        ss.customer_identity,
    )

    st.rerun()


# ============================================================
# CUSTOMER ARCHITECTURE DISPLAY
# ============================================================

def customer_architecture(playback, state):

    ss = st.session_state

    if ss.job is not None:

        pending = ss.pending_query or {}

        with st.container(border=True):

            st.caption("ĐANG XỬ LÝ")

            st.write(
                pending.get("question", "")
            )

            st.info(
                "Ollama đang xử lý yêu cầu..."
            )

            components.html(
                frame_html(
                    """
                    <svg
                        xmlns="http://www.w3.org/2000/svg"
                        viewBox="0 0 500 45"
                    >

                        <rect
                            x="5"
                            y="10"
                            width="490"
                            height="9"
                            rx="5"
                            fill="#cbd5e1"
                        />

                        <rect
                            x="5"
                            y="10"
                            width="100"
                            height="9"
                            rx="5"
                            fill="#0d9488"
                        >

                            <animate
                                attributeName="x"
                                values="5;395;5"
                                dur="1.5s"
                                repeatCount="indefinite"
                            />

                        </rect>

                        <text
                            x="250"
                            y="38"
                            text-anchor="middle"
                            font-size="11"
                            fill="#64748b"
                        >
                            Processing request...
                        </text>

                    </svg>
                    """
                ),
                height=45,
                scrolling=False,
            )

        return

    # --------------------------------------------------------
    # Replay active architecture
    # --------------------------------------------------------

    if playback:

        record = playback["record"]

        route = state["route"]
        stage = state["stage"]

        st.markdown(
            f"**{SHORT[record['method']]}**"
        )

        st.caption(f"{record.get('customer', 'Khách 01')} · {record['question']}")
        st.caption(
            "Giả lập sự cố" if record.get("simulated") else f"Backend: {record['latency']:.2f} giây"
        )

        st.progress(

            (stage + 1) / max(1, len(route)),

            text=(
                "Đang chuyển phiếu..."
                if state["flight"]
                else STAGE_LABELS.get(
                    route[stage],
                    route[stage],
                )
            ),
        )

        components.html(
            pipeline_svg(
                record["method"],
                route=route,
                stage=stage,
                handoff=bool(record["ticket"]),
                done=state["flight"],
            ),
            height=DIAGRAM_HEIGHT,
            scrolling=False,
        )

        if state["flight"]:

            st.warning(
                "✉️ Đang gửi phiếu cho nhân viên..."
            )

        elif stage == len(route) - 1:

            if record["result"]["handoff"]:

                st.warning(
                    "Quyết định: Human Handoff"
                )

            else:

                st.success(
                    "Quyết định: AI Response"
                )

        return

    # --------------------------------------------------------
    # Most recent architecture
    # --------------------------------------------------------

    if ss.records:

        record = ss.records[0]

        route = replay_route(record)

        with st.expander(
            "Kiến trúc xử lý — "
            + SHORT[record["method"]],
            expanded=True,
        ):

            components.html(
                pipeline_svg(
                    record["method"],
                    route=route,
                    stage=len(route) - 1,
                    handoff=bool(record["ticket"]),
                    done=True,
                ),
                height=DIAGRAM_HEIGHT,
                scrolling=False,
            )

        return

    st.markdown(
        """
        <div class="waiting">
            <div class="symbol">💬</div>
            <h3>Chào mừng khách hàng</h3>
            <p>
                Chọn kiến trúc và gửi yêu cầu
                để bắt đầu.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# CUSTOMER CONVERSATION
# ============================================================

def customer_history():

    ss = st.session_state

    if not ss.records:
        return

    st.markdown(
        '<div id="ehrag-customer-result"></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "#### Hội thoại"
    )

    customer_result(
        ss.records[0],
    )

    if len(ss.records) > 1:

        with st.expander(
            f"Lịch sử ({len(ss.records) - 1})"
        ):

            for record in ss.records[1:]:

                customer_result(
                    record,
                    show_inspector=False,
                )


# ============================================================
# LIVE SPLIT-SCREEN WORKSPACE
# ============================================================

def live_workspace():

    ss = st.session_state

    # --------------------------------------------------------
    # Advance the reverse animation.
    # --------------------------------------------------------

    if advance_return():

        st.rerun()

    # --------------------------------------------------------
    # Advance backend and forward animation.
    # --------------------------------------------------------

    if advance():

        if ss.records:

            record = ss.records[0]

            ss.scroll_event = {
                "id": record["id"] + "-result",
                "kind": "result",
                "staff": bool(record["ticket"]),
            }

        st.rerun()

    if ss.queue and not (ss.job or ss.playback or ss.return_flight):
        launch_next()
        st.rerun()

    playback = ss.playback

    busy = is_busy()

    state = {
        "route": [],
        "stage": -1,
        "flight": False,
        "fraction": 0.0,
        "done": False,
    }

    if playback:

        state = playback_state(
            playback["record"],
            playback["started"],
        )

    # --------------------------------------------------------
    # Two completely independent scrollable panels
    # --------------------------------------------------------

    left, right = st.columns(
        [1, 1],
        gap="medium",
    )

    # ========================================================
    # LEFT SCREEN
    # ========================================================

    with left:

        # Fixed heading outside the scrollable container.

        st.markdown(
            """
            <div class="panelhead">
                <b>01 / KHÁCH HÀNG</b>
                <span>
                    Customer Workspace · AI Assistant
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Everything inside this panel scrolls independently.

        with st.container(
            height=PANEL_HEIGHT,
            border=True,
            key="demo_customer",
        ):

            customer_input(busy)
            if ss.queue:
                st.caption(f"Hàng đợi AI: {len(ss.queue)} yêu cầu tiếp theo")
                with st.expander('Khách hàng đang chờ',expanded=False):
                    for item in ss.queue:
                        st.caption(f"{item['customer']} · {item['question'][:80]}")

            if ss.failure:

                st.error(ss.failure)

            customer_architecture(
                playback,
                state,
            )

            if ss.return_flight:

                st.info(
                    "✉️ Nhân viên đang gửi "
                    "phản hồi đến bạn..."
                )

            customer_history()

            st.caption(
                "Hoạt ảnh minh họa quá trình xử lý "
                "sau khi backend trả kết quả."
            )

    # ========================================================
    # RIGHT SCREEN
    # ========================================================

    with right:

        # Fixed heading outside the scrollable container.

        st.markdown(
            """
            <div class="panelhead staff">
                <b>02 / NHÂN VIÊN</b>
                <span>
                    Staff Workspace · Service Desk
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(
            height=PANEL_HEIGHT,
            border=True,
            key="demo_staff",
        ):

            if state["flight"]:

                st.warning(
                    "📨 Đang nhận phiếu từ AI..."
                )

            ticket_cards()
            if ss.records:
                counts=ops_counts()
                st.caption(f"Phiên này: {counts['total']} yêu cầu · {counts['direct']} AI trả lời · {counts['handoff']} chuyển tiếp")

            st.caption(
                "Hàng đợi hỗ trợ của phiên demo."
            )

    # ========================================================
    # PAGE-LEVEL ANIMATION CONTROLLER
    # ========================================================

    flight_config = None

    focus = ss.scroll_event

    # --------------------------------------------------------
    # Forward animation:
    # Human Handoff node -> staff workspace
    # --------------------------------------------------------

    if playback:

        record = playback["record"]

        focus = {
            "id": record["id"] + "-diagram-" + str(state["stage"]),
            "kind": "diagram",
        }

        if state["flight"]:

            elapsed = (
                time.monotonic()
                - playback["started"]
            )

            flow_duration = len(state["route"]) * record.get("step_sec", STEP_SEC)

            remaining = (
                flow_duration
                + record.get("transfer_sec", TRANSFER_SEC)
                - elapsed
            )

            flight_config = {
                "id": record["id"] + "-forward",
                "direction": "forward",
                "remaining_ms": max(
                    100,
                    int(remaining * 1000),
                ),
            }

    # --------------------------------------------------------
    # Reverse animation:
    # Staff workspace -> customer workspace
    # --------------------------------------------------------

    if ss.return_flight:

        flight = ss.return_flight

        elapsed = (
            time.monotonic()
            - flight["started"]
        )

        remaining = (
            flight.get("duration", RETURN_SEC) - elapsed
        )

        flight_config = {
            "id": flight["id"],
            "direction": "backward",
            "ticket_id": flight["ticket_id"],
            "remaining_ms": max(
                100,
                int(remaining * 1000),
            ),
        }

    # Render outside both columns so the animation
    # is not constrained by either panel.

    render_mail_animation(
        flight=flight_config,
        focus=focus,
    )


# ============================================================
# MAIN APPLICATION
# ============================================================

# ============================================================
# LIVE RETRIEVAL DIAGNOSTICS (no second inference / embedding)
# ============================================================

class RetrievalTrace:
    """Observe the actual backend's local scoring arrays, never alter inference."""
    def __init__(self, method):
        self.method = method
        self.data = {}
        self.functions = {retrieval_engine.retrieve_context.__code__,
                          inference_engine.retrieve_variant.__code__}

    def __call__(self, frame, event, arg):
        if event != 'return' or frame.f_code not in self.functions or not isinstance(arg, list):
            return
        try:
            loc = frame.f_locals
            if not all(k in loc for k in ('rows', 'lexical', 'dense')):
                return
            rows, lex, dense = loc['rows'], loc['lexical'], loc['dense']
            if not rows or len(rows) != len(lex) or len(rows) != len(dense):
                return
            if any(r.get('audience') != 'customer' for r in rows):
                return
            use_b = self.method != 'dense'
            use_d = self.method != 'lexical' and loc.get('has_dense', True)
            rb = loc.get('lexrank', loc.get('rb', {}))
            rd = loc.get('denserank', loc.get('rd', {}))
            candidates = []
            final = {h['chunk_id']: i for i, h in enumerate(arg, 1)}
            for i, row in enumerate(rows):
                bm, c = lex[i]; d = dense[i]
                if not bm and (not use_d or d < .45):
                    continue
                sem = max(0., min(1., (d-.30)/.43)) if use_d else 0.
                e = .55*c+.45*sem if use_b and use_d else c if use_b else sem
                rrf = (1/(50+rb[i]) if use_b else 0) + (1/(50+rd[i]) if use_d else 0)
                candidates.append(dict(id=row['id'], title=row['title'], page=row['page'],
                    section=row['section'], bm=bm if use_b else None, c=c if use_b else None,
                    cosine=d if use_d else None, s=sem if use_d else None, evidence=e,
                    bm_rank=rb[i] if use_b else None, dense_rank=rd[i] if use_d else None,
                    rrf=rrf if use_b else None, final_rank=final.get(row['id'])))
            if use_b:
                for rank, item in enumerate(sorted(candidates, key=lambda x:x['rrf'], reverse=True), 1):
                    item['rrf_rank'] = rank
            self.data['ranks'] = [x for x in candidates if x['final_rank'] or
                any(x.get(k) is not None and x[k] <= 5 for k in ('bm_rank','dense_rank','rrf_rank'))]
            self.data['authorized_count'] = len(rows)
            self.data['candidate_count'] = len(candidates)
            query_vector = loc.get('vec', loc.get('v')) if use_d else None
            self.data['map'] = project_vectors(rows, query_vector, final)
        except Exception:
            LOG.debug('Optional retrieval diagnostics unavailable', exc_info=True)


def project_vectors(rows, query_vector=None, final=None):
    """PCA on L2-normalized real BGE-M3 vectors. No synthetic coordinates."""
    final = final or {}
    good, vectors = [], []
    for row in rows:
        if row.get('audience') != 'customer' or row.get('embedding_model') != EMBED_MODEL:
            continue
        try:
            v = np.asarray(json.loads(row['embedding_json']), dtype=np.float64)
            if v.ndim != 1 or not v.size or not np.isfinite(v).all() or np.linalg.norm(v) <= 0:
                continue
            if vectors and v.shape != vectors[0].shape:
                continue
            vectors.append(v / np.linalg.norm(v)); good.append(row)
        except (ValueError, TypeError, KeyError):
            continue
    if not good:
        return {}
    # Bound plotting memory on large corpora, keep all selected hits first.
    if len(good) > 1200:
        indices = sorted(range(len(good)), key=lambda i: (good[i]['id'] not in final, i))[:1200]
        good, vectors = [good[i] for i in indices], [vectors[i] for i in indices]
    x = np.asarray(vectors)
    centered = x - x.mean(axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:2].T
    coords = centered @ basis
    def xy(v):
        return [float(v[0]), float(v[1]) if len(v)>1 else 0.]
    qxy = None
    if query_vector is not None:
        q = np.asarray(query_vector, dtype=np.float64)
        if q.shape == x[0].shape and np.isfinite(q).all() and np.linalg.norm(q)>0:
            qxy = xy((q/np.linalg.norm(q)-x.mean(axis=0)) @ basis)
    variance = float((singular[:2]**2).sum()/max(float((singular**2).sum()),1e-20))
    return dict(points=[dict(id=r['id'], title=r['title'], page=r['page'], section=r['section'],
                  x=xy(p)[0], y=xy(p)[1], rank=final.get(r['id'])) for r,p in zip(good,coords)],
                query=qxy, variance=variance, dimensions=int(x.shape[1]), total=len(rows))


def choose_record(prefix, require_hits=False):
    records = st.session_state.records
    if require_hits:
        records = [r for r in records if r['result'].get('hits')]
    if not records:
        st.info('Chưa có dữ liệu phù hợp. Gửi câu hỏi ở Live Service trước.')
        return None
    by_id = {r['id']:r for r in records}
    chosen = st.selectbox('Truy vấn trong phiên', list(by_id), key=prefix+'_record',
        format_func=lambda k: f"{by_id[k]['timestamp']} · {SHORT[by_id[k]['method']]} · {by_id[k]['question'][:85]}")
    return by_id[chosen]


def map_html(data, top_only=False):
    pts = data.get('points', [])
    if not pts:
        return ''
    q = data.get('query')
    allx = [p['x'] for p in pts]+([q[0]] if q else [])
    ally = [p['y'] for p in pts]+([q[1]] if q else [])
    xmin,xmax,ymin,ymax=min(allx),max(allx),min(ally),max(ally)
    scale=min(770/max(xmax-xmin,1e-9),350/max(ymax-ymin,1e-9))
    sx=lambda x: 443+(x-(xmin+xmax)/2)*scale
    sy=lambda y: 230-(y-(ymin+ymax)/2)*scale
    colors=['#0891b2','#8b5cf6','#d97706','#0d9488','#64748b','#db2777']
    titles=sorted({p['title'] for p in pts})
    palette={t:colors[i%len(colors)] for i,t in enumerate(titles)}
    parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 890 450">',
           '<rect x="1" y="1" width="888" height="448" rx="14" fill="#f8fafc" stroke="#cbd5e1"/>']
    for i in range(9):
        parts.append(f'<path d="M{58+i*96.25} 38 V416" stroke="#dce5ee"/>')
    for i in range(6):
        parts.append(f'<path d="M40 {55+i*70} H850" stroke="#dce5ee"/>')
    if q:
        for p in pts:
            if p['rank']:
                parts.append(f'<path d="M{sx(q[0]):.2f} {sy(q[1]):.2f} L{sx(p["x"]):.2f} {sy(p["y"]):.2f}" stroke="#0d9488" stroke-width="1.7" stroke-dasharray="5 4" opacity=".75"/>')
    for p in sorted(pts,key=lambda p: bool(p['rank'])):
        if top_only and not p['rank']:
            continue
        x,y=sx(p['x']),sy(p['y']); rank=p['rank']; color=palette[p['title']]
        tooltip=esc(f"{p['title']} · Trang {p['page']} · {p['section']} · {p['id']}")
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{7 if rank else 4}" fill="{color}" opacity="{1 if rank else .48}" stroke="{"#0f172a" if rank else "white"}" stroke-width="{2 if rank else 1}"><title>{tooltip}</title></circle>')
        if rank: parts.append(f'<text x="{x+10:.2f}" y="{y-8:.2f}" font-size="12" font-weight="700" fill="#0f172a">#{rank}</text>')
    if q:
        x,y=sx(q[0]),sy(q[1]);parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="17" fill="#dc2626" opacity=".12"/><path d="M{x} {y-10} L{x+10} {y} L{x} {y+10} L{x-10} {y} Z" fill="#dc2626" stroke="white" stroke-width="2"/><text x="{x+13}" y="{y+16}" font-size="12" font-weight="bold" fill="#b91c1c">Query</text>')
    parts.append('<text x="445" y="439" text-anchor="middle" fill="#64748b" font-size="11">PC 1 · PC 2 (trục tung)</text></svg>')
    return frame_html(''.join(parts))


def knowledge_map_page():
    st.subheader('Semantic Knowledge Map')
    st.caption('PCA trên vector BGE-M3 thật; không gian 2D chỉ phục vụ trực quan. Top-K lấy từ thuật toán gốc, không lấy khoảng cách trên hình.')
    mode=st.radio('Nguồn dữ liệu',['Truy vấn đã chạy','Kho khách hàng hiện tại'],horizontal=True,key='map_mode')
    if mode=='Truy vấn đã chạy':
        rec=choose_record('map')
        if not rec:return
        data=rec.get('trace',{}).get('map',{})
        if not data:
            st.info('Lần xử lý không có vector/chẩn đoán khả dụng (ví dụ chuyển tiếp sớm).');return
        if data.get('query') is None:st.caption('Không có vector Query trong lần này (Lexical hoặc không dùng dense).')
    else:
        if st.button('Đọc embedding khách hàng từ SQLite',key='map_load'):
            try:st.session_state.corpus_map=project_vectors(authorized_chunks({'role':'user'}))
            except Exception:LOG.exception('Map failed');st.error('Không thể đọc embedding công khai.')
        data=st.session_state.get('corpus_map',{})
    if not data or not data.get('points'):
        st.info('Chưa có vector phù hợp. Kiểm tra kho tri thức và embedding.');return
    a,b,c=st.columns(3);a.metric('Chunk có vector',len(data['points']));b.metric('Chiều gốc',data['dimensions']);c.metric('Phương sai PCA',f"{data['variance']:.1%}")
    top=st.toggle('Chỉ hiện Top-K',value=False,disabled=not any(p['rank'] for p in data['points']),key='map_top')
    components.html(map_html(data,top),height=450,scrolling=False)
    st.caption('Màu phân theo tài liệu; di chuột để xem nguồn và trang. Chỉ hiển thị chunk được phép truy xuất. Tối đa 1.200 điểm.')
    st.dataframe([{'Nguồn':p['title'],'Trang':p['page'],'Hạng cuối':p['rank'],'Chunk':p['id']} for p in data['points'] if p['rank']],hide_index=True,use_container_width=True)


def ranking_svg(rows, method):
    columns=[('BM25','bm_rank'),('Dense','dense_rank'),('RRF','rrf_rank'),('Top-K cuối','final_rank')]
    columns=[(name,key) for name,key in columns if any(r.get(key) is not None for r in rows)]
    if not columns:return ''
    if len(columns)==1: xs=[440]
    else:xs=[105+i*660/(len(columns)-1) for i in range(len(columns))]
    ranks=sorted(rows,key=lambda r:(r['final_rank'] or 999, r.get('rrf_rank') or 999,r['id']))
    labels={r['id']:f'D{i+1}' for i,r in enumerate(ranks)}
    palette=['#0d9488','#0891b2','#8b5cf6','#d97706','#db2777','#64748b','#2563eb','#9333ea']
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 350">','<rect x="1" y="1" width="878" height="348" rx="12" fill="#f8fafc" stroke="#cbd5e1"/>']
    for (label,key),x in zip(columns,xs):out.append(f'<text x="{x}" y="24" text-anchor="middle" font-size="14" font-weight="bold" fill="#1e293b">{label}</text>')
    for i in range(1,6):
        y=38+i*51;out.append(f'<path d="M35 {y} H850" stroke="#e2e8f0"/><text x="12" y="{y+4}" font-size="11" fill="#64748b">#{i}</text>')
    for i,r in enumerate(ranks):
        color=palette[i%len(palette)]; coords=[]
        for (_,key),x in zip(columns,xs):
            v=r.get(key)
            if v is not None and 1<=v<=5:coords.append((x,38+v*51))
            else:coords.append(None)
        for a,b in zip(coords,coords[1:]):
            if a and b:out.append(f'<path class="rank-link" d="M{a[0]} {a[1]} C{(a[0]+b[0])/2} {a[1]} {(a[0]+b[0])/2} {b[1]} {b[0]} {b[1]}" stroke="{color}" stroke-width="2.3" opacity=".65" fill="none"/>')
        for xy in coords:
            if xy:
                x,y=xy;out.append(f'<rect class="rank-card" x="{x-23}" y="{y-14}" width="46" height="28" rx="7" fill="{color}"/><text x="{x}" y="{y+4}" text-anchor="middle" font-size="12" font-weight="bold" fill="white">{labels[r["id"]]}</text>')
    out.append('<style>@keyframes rankDraw { from {stroke-dashoffset: 1800} to {stroke-dashoffset: 0} } path.rank-link {stroke-dasharray:1800;animation:rankDraw 1.6s ease-out both} @keyframes rankNode {from{opacity:0}to{opacity:1}} .rank-card{animation:rankNode .8s ease-out both}</style></svg>')
    return frame_html(''.join(out)), labels


def gate_svg(e,threshold):
    """Visualize effective thresholds; marker represents an actual score or labelled formula input."""
    g=.24;t=max(g,min(1.,float(threshold)));e=max(0.,min(1.,float(e)))
    x=lambda v: 24+712*v
    p=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 115">','<rect x="1" y="1" width="758" height="113" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>']
    for a,b,color in [(0,g,'#dc2626'),(g,t,'#d97706'),(t,1,'#0d9488')]:
        if b>a:p.append(f'<rect x="{x(a)}" y="46" width="{712*(b-a)}" height="20" fill="{color}" opacity=".78"/>')
    for v,label in [(0,'0'),(g,'0.24'),(t,f'{t:.2f}'),(1,'1')]:
        p.append(f'<path d="M{x(v)} 42 V73" stroke="#475569"/><text x="{x(v)}" y="88" text-anchor="middle" font-size="12" fill="#334155">{label}</text>')
    ex=x(e);label_x=min(700,max(60,ex));p.append(f'<path d="M{ex} 29 V73" stroke="#0f172a" stroke-width="2.5"/><path d="M{ex-6} 32 L{ex+6} 32 L{ex} 42 Z" fill="#0f172a"/><text x="{label_x}" y="22" font-size="14" text-anchor="middle" font-weight="bold" fill="#0f172a">E = {e:.4f}</text>')
    p.append('</svg>');return frame_html(''.join(p))


def gate_view(e, method, hits=True):
    if method=='no_gate':
        st.info('Evidence Gate bị loại bỏ trong cấu hình này. Kiểm tra nguồn/đầu ra vẫn tồn tại.');return
    t=float(RAG_MIN_RELEVANCE)
    if not hits:st.warning('Không có nguồn; không đánh giá ngưỡng dựa trên điểm giả.');return
    st.progress(max(0.,min(1.,float(e))),text=f'E max = {e:.4f} · ngưỡng sinh 0.24 · ngưỡng định tuyến {t:.2f}')
    components.html(gate_svg(e,t),height=115,scrolling=False)
    if e<.24:st.warning('Dưới ngưỡng sinh: bỏ qua Generation.')
    elif e<t:st.warning('Có thể sinh câu trả lời nhưng phải chuyển tiếp do điểm E.')
    else:st.success('Vượt ngưỡng điểm E; còn phụ thuộc kiểm tra đầu ra và yêu cầu cá nhân.')


def evidence_formula_lab():
    st.markdown('#### Phòng thử công thức (không thay đổi backend)')
    a,b=st.columns(2)
    c=a.slider('Lexical Coverage C',0.,1.,.55,.01,key='formula_c')
    s=b.slider('Semantic Score S',0.,1.,.70,.01,key='formula_s')
    alpha=st.slider('Trọng số Lexical α',0.,1.,.55,.01,key='formula_alpha')
    threshold=st.slider('Ngưỡng định tuyến giả định',.24,1.,min(1.,max(.24,float(RAG_MIN_RELEVANCE))),.01,key='formula_threshold')
    e=alpha*c+(1-alpha)*s
    st.latex(r'E=\alpha C+(1-\alpha)S')
    st.metric('E minh họa',f'{e:.4f}');st.progress(e)
    components.html(gate_svg(e,threshold),height=115,scrolling=False)
    st.caption('Nếu là E max: '+('bỏ qua sinh' if e<.24 else 'chuyển tiếp theo ngưỡng' if e<threshold else 'vượt ngưỡng; còn kiểm tra đầu ra'))
    a,b,d=st.columns(3);rb=a.number_input('Hạng BM25',1,1000,3,key='formula_rb');rd=b.number_input('Hạng Dense',1,1000,2,key='formula_rd');lam=d.number_input('λ',0.,.10,.03,.005,key='formula_lambda')
    rrf=1/(50+rb)+1/(50+rd)
    st.latex(r'F=\frac{1}{50+r_B}+\frac{1}{50+r_D}+\lambda E')
    a,b=st.columns(2);a.metric('RRF',f'{rrf:.5f}');b.metric('F',f'{rrf+lam*e:.5f}')


def public_seed_pdf(hit):
    """Only expose an exact public document whose bytes match the active DB hash."""
    filename=hit.get('source','')
    if not filename or Path(filename).name!=filename or not filename.lower().endswith('.pdf'):
        return None
    for doc in list_docs({'role':'user'}):
        if doc['audience']!='customer' or doc['filename']!=filename:continue
        if not str(hit.get('chunk_id','')).startswith(doc['id']+':'):continue
        path=KNOWLEDGE_DIR/filename
        if not path.is_file() or not path.resolve().is_relative_to(KNOWLEDGE_DIR.resolve()):continue
        payload=path.read_bytes()
        if hashlib.sha256(payload).hexdigest()==doc['sha256']:
            return payload
    return None


def citation_view(record):
    hits=record['result'].get('hits') or []
    if not hits:return
    i=st.selectbox('Nguồn để mở',list(range(1,len(hits)+1)),key='source_pick_'+record['id'],format_func=lambda i:f'[{i}] {hits[i-1]["title"]} · trang {hits[i-1]["page"]}')
    hit=hits[i-1]
    st.caption('Được trích dẫn bởi AI' if i in (record['result'].get('meta') or {}).get('cited_ids',[]) else 'Nguồn truy xuất, chưa được AI trích dẫn')
    st.text(hit['text'])
    try:payload=public_seed_pdf(hit)
    except Exception:payload=None;LOG.debug('PDF unavailable',exc_info=True)
    if payload:
        st.download_button('Tải PDF nguồn',payload,file_name=hit['source'],mime='application/pdf',key='pdf_'+record['id'])
        if st.checkbox('Xem văn bản đúng trang PDF',key='pdf_page_'+record['id']):
            pages=dict(extract_file(hit['source'],payload))
            st.text(pages.get(int(hit['page']),'Không có văn bản trang này.'))
    else:st.caption('Chỉ có chunk trong SQLite; không có file PDF khớp hash để mở an toàn.')


def inspector_page():
    st.subheader('Architecture Inspector')
    rec=choose_record('inspect')
    if rec:
        route=replay_route(rec)
        components.html(pipeline_svg(rec['method'],route,len(route)-1,bool(rec['ticket']),True),height=350,scrolling=False)
        inspector(rec)
        trace=rec.get('trace',{}); rows=trace.get('ranks',[])
        st.markdown('#### Ranking Race')
        if rows:
            rendered=ranking_svg(rows,rec['method'])
            if rendered:
                diagram,labels=rendered
                components.html(diagram,height=350,scrolling=False)
                st.dataframe([{'Doc':labels[r['id']], 'Nguồn':r['title'], 'Trang':r['page'], 'BM25':r['bm_rank'], 'Dense':r['dense_rank'], 'RRF':r.get('rrf_rank'), 'Hạng cuối':r['final_rank'],'C':r['c'],'S':r['s'],'E':r['evidence']} for r in rows],hide_index=True,use_container_width=True)
                st.caption('Hạng trung gian tái dựng từ mảng điểm của lần chạy thật. Chỉ nối những hạng 1–5 tồn tại ở hai cột liên tiếp; BM25 và Dense là hai nhánh song song. Không tạo thứ hạng giả.')
        else:st.info('Không có hạng trung gian cho yêu cầu này.')
        if rows:
            st.markdown('#### Thành phần Evidence Score')
            final_rows=sorted([x for x in rows if x.get('final_rank')],key=lambda x:x['final_rank'])
            for x in final_rows:
                st.caption(f"#{x['final_rank']} · {x['title']} · trang {x['page']}")
                if rec['method'] in ('hybrid','standard_hybrid','no_gate') and x['c'] is not None and x['s'] is not None:
                    st.markdown(f"`0.55 × {x['c']:.4f} + 0.45 × {x['s']:.4f} = {x['evidence']:.4f}`")
                else:st.caption(f"E = {x['evidence']:.4f} (tín hiệu đơn theo cấu hình)")
                st.progress(max(0.,min(1.,x['evidence'])))
        st.markdown('#### Evidence Gate')
        gate_view(float(rec['result'].get('evidence_score') or 0),rec['method'],bool(rec['result'].get('hits')))
        st.caption('Quyết định thật: '+('Human Handoff' if rec['result']['handoff'] else 'AI Response')+' · '+str(rec['result'].get('reason') or ''))
        st.markdown('#### Nguồn và trích dẫn')
        citation_view(rec)
    with st.expander('Điều chỉnh tham số minh họa',expanded=False):evidence_formula_lab()


# ============================================================
# LIVE COMPARISON & RESILIENCE (no saved benchmark statistics)
# ============================================================

def compare_worker(question,a,b):
    return [run_query(a,question,'So sánh'),run_query(b,question,'So sánh')]


def finish_lab():
    ss=st.session_state
    if not ss.lab_job or not ss.lab_job.done():return
    try:
        result=ss.lab_job.result()
        if ss.lab_kind=='comparison':ss.comparison=result
        elif ss.lab_kind=='sandbox':ss.sandbox_result=result
    except Exception:
        LOG.exception('Demo lab error');ss.lab_error='Không hoàn thành tác vụ. Kiểm tra log và Ollama.'
    finally:ss.lab_job=None;ss.lab_kind=None
    st.rerun()


def comparison_page():
    st.subheader('Live Architecture Comparison')
    st.caption('Cùng câu hỏi, hai lần suy luận thực chạy tuần tự để giảm áp lực VRAM. Không tạo phiếu và không dùng kết quả benchmark.')
    busy=is_busy();ss=st.session_state
    with st.form('compare_form'):
        a,b=st.columns(2)
        left=a.selectbox('Phương pháp A',list(METHODS),format_func=METHODS.get,index=0,disabled=busy)
        right=b.selectbox('Phương pháp B',list(METHODS),format_func=METHODS.get,index=3,disabled=busy)
        question=st.text_area('Câu hỏi chung',value='Thiết bị tiêu chuẩn được bảo hành bao nhiêu tháng?',max_chars=3000,disabled=busy)
        sent=st.form_submit_button('Chạy so sánh thật',type='primary',disabled=busy)
    if sent:
        if not question.strip() or left==right:st.warning('Nhập câu hỏi và chọn hai phương pháp khác nhau.')
        else:
            ss.lab_error=None;ss.comparison=[];ss.lab_kind='comparison';ss.lab_job=pool().submit(compare_worker,question.strip(),left,right);st.rerun()
    if ss.lab_job:st.info('Đang xử lý hai phương pháp bằng backend…')
    if ss.get('lab_error'):st.error(ss.lab_error)
    if ss.comparison:
        for col,rec in zip(st.columns(2),ss.comparison):
            with col:
                r=rec['result'];st.markdown('### '+SHORT[rec['method']]);st.caption(rec['question'])
                st.metric('Độ trễ lần chạy',f"{rec['latency']:.2f} s")
                if r['handoff']:st.warning('Human Handoff')
                else:st.success('AI Response')
                st.write(r.get('answer',''));st.caption(r.get('reason',''))
                route=replay_route(rec);components.html(pipeline_svg(rec['method'],route,len(route)-1,bool(rec['ticket']),True),height=330,scrolling=False)
                inspector(rec)
        st.caption('Không đánh giá Accuracy/F1 từ câu hỏi chưa có nhãn; độ trễ bị ảnh hưởng bởi thứ tự và trạng thái nạp mô hình.')


def queue_from_page(items):
    ss=st.session_state
    if is_busy():return
    if len(ss.records)+len(items)>MAX_HISTORY:
        st.warning("Phiên đạt giới hạn 200 yêu cầu. Làm mới để tiếp tục.")
        return
    ss.queue.extend(items)
    ss.next_page='Live Service'
    st.rerun()


def launch_next():
    ss=st.session_state
    if not ss.queue:return
    item=ss.queue.pop(0)
    ss.failure=None;ss.scroll_event=None
    ss.pending_query=item
    ss.job=pool().submit(run_query,item['method'],item['question'],item['customer'],item.get('simulate_error',False))


def resilience_page():
    st.subheader('Resilience Lab')
    st.caption('Chọn kịch bản để gửi vào luồng Live Service. Không tắt Ollama và không cấp quyền nhân viên cho người dùng ẩn danh.')
    scenarios=[('RBAC','Ai phê duyệt đề nghị làm thêm giờ của nhân viên?',False,'Chỉ truy xuất nguồn customer; câu hỏi không tự cấp thêm quyền.'),
        ('Ngoài phạm vi','Công ty có dịch vụ đặt vé máy bay quốc tế không?',False,'Quan sát điểm E và quyết định thật, không ép hệ thống chuyển tiếp.'),
        ('Xác minh cá nhân','Đơn hàng của tôi đang ở đâu?',False,'Guard có thể chuyển tiếp sớm.'),
        ('Giả lập lỗi AI','Tôi cần tư vấn về bảo hành.',True,'Tiêm lỗi ở lớp demo; không gọi Ollama, không làm thay đổi dịch vụ thật.')]
    try:
        rows=authorized_chunks({'role':'user'})
        if any(r.get('audience')!='customer' for r in rows):raise PermissionError('Unexpected audience')
        a,b=st.columns(2);a.metric('Chunk khách hàng được phép',len(rows));b.metric('Nguồn nội bộ trả về',0)
        st.caption('Đọc bằng API lọc quyền của backend; không đọc tên, văn bản hay embedding nội bộ.')
    except Exception:st.error('Không xác minh được phạm vi nguồn.')
    method=st.selectbox('Kiến trúc',list(METHODS),format_func=METHODS.get,index=3,key='res_method',disabled=is_busy())
    for i,(name,q,sim,desc) in enumerate(scenarios):
        with st.container(border=True):
            st.markdown('**'+name+'**');st.write(q);st.caption(desc)
            if st.button('Trình diễn '+name,key=f'res_{i}',disabled=is_busy()):
                queue_from_page([dict(method=method,question=q,customer='Khách 01',simulate_error=sim)])


# ============================================================
# SANDBOX KNOWLEDGE UPDATE (isolated subprocess / temporary SQLite)
# ============================================================

SANDBOX_CHILD = r'''
import sys,json,base64,sqlite3
from pathlib import Path
from rag_engine.config import SQLITE_PATH
from rag_engine.documents import init_docs, ingest, refresh_embeddings, _chunk_pages, extract_file
from rag_engine.benchmark_inference import infer
from rag_engine.auth import db
p=json.load(sys.stdin)
init_docs()
source=sqlite3.connect(Path(p['source_db']).resolve().as_uri()+'?mode=ro',uri=True)
source.execute('BEGIN')
with db() as dst:
    docs=source.execute("SELECT id,title,filename,audience,sha256,NULL,created_at,updated_at,seeded FROM documents WHERE audience='customer'").fetchall()
    dst.executemany('INSERT INTO documents VALUES(?,?,?,?,?,?,?,?,?)', [tuple(d[:5])+(None,)+tuple(d[6:]) for d in docs])
    chunks=source.execute("SELECT c.id,c.document_id,c.section,c.page,c.content,c.embedding_json,c.embedding_model FROM chunks c JOIN documents d ON d.id=c.document_id WHERE d.audience='customer'").fetchall()
    dst.executemany('INSERT INTO chunks VALUES(?,?,?,?,?,?,?)',chunks)
source.close()
payload=base64.b64decode(p['payload'])
parts=_chunk_pages(extract_file(p['filename'],payload))
if len(parts)>60:raise ValueError('Demo supports at most 60 new chunks')
refresh_embeddings()
before=infer(p['question'],'user',p['method'],False)
added=ingest(None,'demo_policy_'+p['filename'],payload,'customer',seeded=True,title='Chính sách thử nghiệm mới')
indexed=refresh_embeddings()
after=infer(p['question'],'user',p['method'],False)
for r in (before,after):
    if any(h.get('audience')!='customer' for h in r.get('hits') or []):raise PermissionError('Unauthorized result')
print(json.dumps(dict(before=before,after=after,added=added,indexed=indexed,original_chunks=len(chunks)),ensure_ascii=False))
'''


def sandbox_worker(filename,payload,question,method):
    import tempfile
    if Path(filename).name!=filename or len(filename)>120 or not payload or len(payload)>2*1024*1024:
        raise ValueError('Invalid sandbox file')
    # Validate before spending time on Ollama.
    if len(_chunk_pages(extract_file(filename,payload)))>60:raise ValueError('Too many sandbox chunks')
    with tempfile.TemporaryDirectory(prefix='ehrag-sandbox-') as tmp:
        env=os.environ.copy();env['RAG_DATA_DIR']=tmp
        for key in list(env):
            if key.startswith('BOOTSTRAP_ADMIN_'):env.pop(key,None)
        req=dict(source_db=str(SQLITE_PATH.resolve()),filename=filename,payload=base64.b64encode(payload).decode('ascii'),question=question,method=method)
        cp=subprocess.run([sys.executable,'-c',SANDBOX_CHILD],input=json.dumps(req),text=True,encoding='utf-8',capture_output=True,env=env,cwd=str(Path(__file__).resolve().parent),timeout=900)
        if cp.returncode:
            LOG.warning('Sandbox child failed with code %s',cp.returncode)
            raise RuntimeError('Sandbox ingestion/inference failed')
        return json.loads(cp.stdout.strip().splitlines()[-1])


def knowledge_update_page():
    st.subheader('Knowledge Update Sandbox')
    st.caption('Chỉ sao chép tài liệu khách hàng vào SQLite tạm. Parsing → Chunking → Embedding → Retrieval → trả lời trước/sau. Không sửa kho tri thức gốc, không cần quyền staff.')
    busy=is_busy();ss=st.session_state
    mode=st.radio('Nguồn cập nhật',['Chính sách mẫu giả lập','Tải tài liệu thử nghiệm'],horizontal=True,disabled=busy)
    if mode=='Chính sách mẫu giả lập':
        content=st.text_area('Nội dung chính sách mới',value='## Chính sách thử nghiệm\nGói hỗ trợ KIMCUONG-DEMO có thời hạn hỗ trợ kỹ thuật 18 tháng kể từ ngày kích hoạt. Đây là chính sách giả lập chỉ dùng trong bản demo, không có hiệu lực thực tế.',max_chars=10000,disabled=busy)
        filename='policy.txt';payload=content.encode('utf-8')
    else:
        f=st.file_uploader('PDF / DOCX / TXT / MD, tối đa 2 MB',type=['pdf','docx','txt','md'],disabled=busy)
        filename=f.name if f else '';payload=f.getvalue() if f else b''
    question=st.text_input('Câu hỏi trước và sau cập nhật','Gói hỗ trợ KIMCUONG-DEMO có thời hạn hỗ trợ kỹ thuật bao lâu?',max_chars=3000,disabled=busy)
    method=st.selectbox('Kiến trúc',list(METHODS),index=3,format_func=METHODS.get,key='kb_method',disabled=busy)
    if st.button('Chạy cập nhật kho tạm và hỏi lại',type='primary',disabled=busy):
        if not question.strip() or not payload or len(payload)>2*1024*1024:st.warning('Cần tài liệu hợp lệ và câu hỏi.')
        else:
            ss.lab_error=None;ss.sandbox_result=None;ss.lab_kind='sandbox';ss.lab_job=pool().submit(sandbox_worker,filename,payload,question.strip(),method);st.rerun()
    if ss.lab_job:st.info('Đang lập kho tạm, chạy inference trước/sau và tạo embedding mới…')
    if ss.get('lab_error'):st.error(ss.lab_error)
    res=ss.sandbox_result
    if res:
        a,b,c=st.columns(3);a.metric('Chunk gốc',res['original_chunks']);b.metric('Chunk nạp mới',res['added']['chunks']);c.metric('Embedding xử lý',res['indexed']['processed'])
        for col,key,label in zip(st.columns(2),['before','after'],['Trước cập nhật','Sau cập nhật']):
            with col:
                r=res[key];st.markdown('### '+label);st.write(r.get('answer',''));st.caption('Handoff' if r['handoff'] else 'AI Response')
                st.dataframe([{'Nguồn':h['title'],'Trang':h['page'],'E':h['evidence_score']} for h in r.get('hits',[])],hide_index=True,use_container_width=True)
        st.caption('Kết quả thật của hai lần chạy; không bảo đảm chính sách mới đứng Top-1. SQLite tạm đã được dọn sau khi tiến trình kết thúc.')


# ============================================================
# OPERATIONS / FEEDBACK / PRESENTATION SETTINGS
# ============================================================

def rating_widget(record):
    ss=st.session_state;rid=record['id']
    if rid in ss.feedback:st.caption(f"Đánh giá đã ghi: {ss.feedback[rid]}/5");return
    if is_busy():return
    with st.form('rating_'+rid):
        val=st.radio('Mức độ hài lòng',list(range(1,6)),index=4,horizontal=True,key='stars_'+rid,format_func=lambda n:'★'*n)
        if st.form_submit_button('Gửi đánh giá'):
            ss.feedback[rid]=int(val);st.rerun()


def render_kanban(tickets):
    with st.expander('Kanban · Hàng đợi hỗ trợ',expanded=False):
        for col,(status,label) in zip(st.columns(3),STATUS.items()):
            with col:
                st.caption(label)
                for t in tickets:
                    if t['status']==status:
                        with st.container(border=True):st.caption(t['id']);st.write(t.get('customer','Khách 01'));st.caption(t['question'][:55])


def ops_counts():
    ss=st.session_state;records=ss.records;tickets=list(ss.tickets.values())
    real=[r for r in records if not r.get('simulated')]
    elapsed=[r['latency'] for r in real]
    waits=[t['accepted_mono']-t['created_mono'] for t in tickets if t.get('accepted_mono') is not None]
    done=[t['resolved_mono']-t['accepted_mono'] for t in tickets if t.get('resolved_mono') is not None and t.get('accepted_mono') is not None]
    return dict(total=len(records),direct=sum(not r['result']['handoff'] for r in records),handoff=sum(bool(r['result']['handoff']) for r in records),
        simulated=len(records)-len(real),resolved=sum(t['status']=='resolved' for t in tickets),mean=sum(elapsed)/len(elapsed) if elapsed else None,
        wait=sum(waits)/len(waits) if waits else None,service=sum(done)/len(done) if done else None,
        satisfaction=sum(ss.feedback.values())/len(ss.feedback) if ss.feedback else None)


def live_flow_svg(c, queued=0):
    n=c['total'];direct=c['direct'];handoff=c['handoff'];resolved=c['resolved']
    w=860;h=235
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">','<rect x="1" y="1" width="858" height="233" rx="14" fill="#f8fafc" stroke="#cbd5e1"/>']
    def edge(x,y,x2,y2,count,color):
        if count:out.append(f'<path d="M{x} {y} C{(x+x2)/2} {y} {(x+x2)/2} {y2} {x2} {y2}" fill="none" stroke="{color}" stroke-width="{max(2,45*count/max(n,1))}" opacity=".35"/>')
    def node(x,y,label,val,color):
        out.append(f'<rect x="{x}" y="{y}" width="142" height="56" rx="8" fill="white" stroke="{color}" stroke-width="1.6"/><text x="{x+71}" y="{y+20}" text-anchor="middle" font-size="12" fill="#334155">{label}</text><text x="{x+71}" y="{y+41}" text-anchor="middle" font-size="19" font-weight="bold" fill="{color}">{val}</text>')
    edge(163,116,270,55,direct,'#0891b2');edge(163,116,270,168,handoff,'#d97706');edge(412,168,560,123,resolved,'#0d9488');edge(412,168,560,196,max(0,handoff-resolved),'#d97706')
    node(21,88,'Đã xử lý',n,'#64748b');node(270,27,'AI phản hồi',direct,'#0891b2');node(270,140,'Chuyển nhân viên',handoff,'#d97706');node(560,95,'Đã hoàn thành',resolved,'#0d9488');node(560,168,'Chưa hoàn thành',max(0,handoff-resolved),'#d97706')
    if queued:out.append(f'<text x="835" y="20" text-anchor="end" fill="#64748b" font-size="12">Chờ AI: {queued}</text>')
    out.append('</svg>');return frame_html(''.join(out))


def operations_page():
    st.subheader('Service Operations · Phiên hiện tại')
    st.caption('Chỉ thống kê các yêu cầu đã gửi trong phiên demo. Không lấy số liệu benchmark hoặc suy diễn Accuracy/F1.')
    c=ops_counts()
    for col,(label,value) in zip(st.columns(4),[('Yêu cầu',c['total']),('AI trả lời',c['direct']),('Chuyển tiếp',c['handoff']),('Phiếu hoàn thành',c['resolved'])]):col.metric(label,value)
    for col,(label,val) in zip(st.columns(4),[('Độ trễ AI (s)',c['mean']),('Chờ nhận phiếu (s)',c['wait']),('Xử lý phiếu (s)',c['service']),('Hài lòng (/5)',c['satisfaction'])]):col.metric(label,'—' if val is None else f'{val:.2f}')
    st.caption(f"Sự cố giả lập: {c['simulated']} · không tính vào latency AI. Thời gian xử lý phiếu gồm cả hiệu ứng thư trả lời. Chỉ tính các phiếu có mốc thời gian tương ứng.")
    if c['total']:
        st.progress(c['direct']/c['total'],text=f"AI trả lời {c['direct']}/{c['total']} · Handoff {c['handoff']}/{c['total']}")
        components.html(live_flow_svg(c,len(st.session_state.queue)),height=240,scrolling=False)
    render_kanban(list(st.session_state.tickets.values()))
    st.markdown('#### Nhiều khách hàng / hàng đợi AI')
    st.caption('Tiếp nhận một nhóm câu hỏi cùng lúc, xử lý tuần tự bằng Ollama; mỗi kết quả được phát lại và tạo phiếu thực của phiên demo.')
    with st.form('batch_form'):
        method=st.selectbox('Kiến trúc',list(METHODS),index=3,format_func=METHODS.get,disabled=is_busy())
        n=st.slider('Số khách hàng',1,MAX_BATCH,3,disabled=is_busy())
        text=st.text_area('Câu hỏi (mỗi dòng một câu; lặp nếu thiếu)',value='Thiết bị tiêu chuẩn được bảo hành bao nhiêu tháng?\nĐơn hàng của tôi đang ở đâu?\nCông ty có dịch vụ đặt vé máy bay không?',disabled=is_busy())
        sent=st.form_submit_button('Tiếp nhận nhóm yêu cầu',type='primary',disabled=is_busy())
    if sent:
        questions=[q.strip() for q in text.splitlines() if q.strip()]
        if not questions or any(len(q)>3000 for q in questions):st.warning('Cần ít nhất một câu hỏi, mỗi câu tối đa 3000 ký tự.')
        else:queue_from_page([dict(method=method,question=questions[i%len(questions)],customer=f'Khách {i+1:02d}') for i in range(n)])
    if st.session_state.records:
        st.dataframe([{'Khách':r.get('customer'),'Kiến trúc':SHORT[r['method']],'Câu hỏi':r['question'],'Định tuyến':'Handoff' if r['result']['handoff'] else 'AI','Giây':None if r.get('simulated') else round(r['latency'],3),'Giả lập lỗi':r.get('simulated',False)} for r in st.session_state.records],hide_index=True,use_container_width=True)


def presentation_settings():
    ss=st.session_state
    with st.sidebar:
        st.markdown('### Trình chiếu')
        st.slider('Tốc độ các bước (×)',.5,2.,step=.25,key='animation_speed',disabled=is_busy())
        st.slider('Thời gian thư bay (giây)',2.,6.,step=.5,key='mail_seconds',disabled=is_busy())
        st.checkbox('Âm báo thư đến',key='sound_enabled',disabled=is_busy())
        components.html('''<button id="full" style="border:1px solid #94a3b8;padding:8px 12px;border-radius:7px;background:#f8fafc;color:#0f172a;width:100%;cursor:pointer">⛶ Toàn màn hình</button><script>
        try {const w=window.parent,d=w.document;document.getElementById('full').onclick=()=>{if(d.fullscreenElement)d.exitFullscreen();else d.documentElement.requestFullscreen().catch(()=>{});};
        if(!w.__ehragAudioListener){d.addEventListener('pointerdown',()=>{try{w.__ehragAudio=w.__ehragAudio||new (w.AudioContext||w.webkitAudioContext)();w.__ehragAudio.resume();}catch(_){}},{passive:true});w.__ehragAudioListener=true;}}catch(_){}
        </script>''',height=44)
        st.caption('Nếu trình duyệt chặn toàn màn hình, dùng F11. Âm báo tùy thuộc quyền phát âm thanh của trình duyệt.')
        st.caption('Dữ liệu giả lập · chỉ truy xuất customer · phiếu và đánh giá lưu theo phiên.')


def main():

    st.set_page_config(
        page_title="EH-RAG Live Service Lab",
        page_icon="🧭",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown(
        CSS,
        unsafe_allow_html=True,
    )

    st.markdown(
        LAYOUT_CSS,
        unsafe_allow_html=True,
    )

    extended_state_init()

    # --------------------------------------------------------
    # Compact header
    # --------------------------------------------------------

    st.html(
        """
        <div class="hero">
            <div class="eyebrow">
                INT3501 2 · NHÓM 1 · SERVICE INTELLIGENCE
            </div>

            <h1>EH-RAG Live Service Lab</h1>

            <p>
                Evidence-aware Hybrid Retrieval-Augmented Generation
                &nbsp; | &nbsp;
                Human–AI Service Collaboration
            </p>
        </div>
        """
    )
    # --------------------------------------------------------
    # Backend connection
    # --------------------------------------------------------

    if not SQLITE_PATH.exists():

        st.error(
            "Không tìm thấy cơ sở dữ liệu SQLite. "
            "Hãy khởi động ứng dụng chính trước."
        )

        st.stop()

    health = model_health()

    a, b, c, d = st.columns(
        [2, 2, 2, 1],
    )

    a.caption(
        "🟢 Ollama Online"
        if health["online"]
        else "🔴 Ollama Offline"
    )

    b.caption(
        f"{'🟢' if health['chat'] else '🔴'} "
        f"{CHAT_MODEL}"
    )

    c.caption(
        f"{'🟢' if health['embed'] else '🔴'} "
        f"{EMBED_MODEL}"
    )

    if d.button(
        "Làm mới",
        use_container_width=True,
        disabled=is_busy(),
    ):

        for key in list(
            st.session_state.keys()
        ):

            del st.session_state[key]

        st.rerun()

    # --------------------------------------------------------
    # Automatically refresh ONLY while processing
    # or playing an animation.
    #
    # When idle, stop periodic reruns so the user
    # can type and scroll without interruption.
    # --------------------------------------------------------

    if st.session_state.get('next_page'):
        st.session_state.page=st.session_state.pop('next_page')
    presentation_settings()
    pages={
        'Live Service':live_workspace,
        'Knowledge Map':knowledge_map_page,
        'Inspector':inspector_page,
        'Live Comparison':comparison_page,
        'Resilience':resilience_page,
        'Knowledge Update':knowledge_update_page,
        'Operations':operations_page,
    }
    page=st.radio('Chế độ trình diễn',list(pages),key='page',horizontal=True,disabled=is_busy(),label_visibility='collapsed')
    # Only the selected workspace is rendered. No inactive page runs inference.
    def selected_workspace():
        finish_lab()
        pages[page]()
    st.fragment(run_every=REFRESH_SEC if is_busy() else None)(selected_workspace)()

    st.caption(
        "EH-RAG · Nguyễn Hải Phong · "
        "Trần Anh Dũng · Nguyễn Tiến Mạnh"
        " | Trường Đại học Công nghệ – ĐHQGHN"
    )


if __name__ == "__main__":

    main()