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


"""
from __future__ import annotations

import html
import logging
import time
import uuid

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
}

# Thời gian hoạt ảnh minh họa, không phải độ trễ backend.
STEP_SEC = 0.9
TRANSFER_SEC = 2.0
REFRESH_SEC = 0.4

MAX_HISTORY = 50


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

def run_query(method, question):
    """
    Sử dụng inference thật từ rag_engine.

    Quyền truy xuất luôn là khách hàng.
    Không sử dụng tài khoản admin hoặc nhân viên.
    Không ghi vào hội thoại hay phiếu của ứng dụng chính.
    """

    question = question.strip()

    if method not in METHODS:
        raise ValueError("Kiến trúc không hợp lệ.")

    if not 1 <= len(question) <= 3000:
        raise ValueError(
            "Câu hỏi phải có từ 1 đến 3000 ký tự."
        )

    started = time.monotonic()

    try:
        result = infer(
            question,
            "user",
            method,
            False,
        )

        if result.get("handoff") is None:
            raise RuntimeError(
                "Backend không trả về quyết định định tuyến."
            )

        # Không hiển thị nguồn nằm ngoài phạm vi khách hàng.
        hits = result.get("hits") or []

        if any(
            hit.get("audience") != "customer"
            for hit in hits
        ):
            raise PermissionError(
                "Nguồn truy xuất không thuộc quyền khách hàng."
            )

    except Exception as exc:
        LOG.exception(
            "Demo inference failed: %s",
            method,
        )

        # Chính sách dự phòng của demo khi backend gặp lỗi.
        result = {
            "answer": (
                "Hệ thống AI chưa thể xử lý yêu cầu. "
                "Nhân viên sẽ tiếp tục hỗ trợ khách hàng."
            ),
            "hits": [],
            "meta": {
                "service_error": True,
            },
            "handoff": True,
            "reason": (
                "Lỗi dịch vụ AI hoặc không xác minh được "
                "phạm vi truy xuất."
            ),
            "evidence_score": 0.0,
            "error": type(exc).__name__,
        }

    latency = time.monotonic() - started

    ticket_id = None

    if result["handoff"]:
        ticket_id = (
            "TK-"
            + uuid.uuid4().hex[:8].upper()
        )

    return {
        "id": uuid.uuid4().hex,
        "method": method,
        "question": question,
        "result": result,
        "latency": latency,
        "ticket": ticket_id,
        "timestamp": now_text(),
    }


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
        len(route) * STEP_SEC
    )

    stage = min(
        len(route) - 1,
        int(elapsed / STEP_SEC),
    )

    has_ticket = bool(record["ticket"])

    flight = (
        has_ticket
        and flow_duration <= elapsed
        < flow_duration + TRANSFER_SEC
    )

    total_duration = flow_duration + (
        TRANSFER_SEC if has_ticket else 0.0
    )

    done = elapsed >= total_duration

    fraction = 0.0

    if flight:
        fraction = (
            elapsed - flow_duration
        ) / TRANSFER_SEC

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

                    append_edge(
                        path,
                        color,
                        3,
                        animated=is_active,
                    )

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

def bridge_svg(
    waiting=False,
    flight=False,
    delivered=False,
    fraction=0.0,
):
    if flight:

        message = (
            "ĐANG CHUYỂN YÊU CẦU "
            "TỪ AI SANG NHÂN VIÊN"
        )

        color = "#d97706"

    elif delivered:

        message = (
            "PHIẾU ĐÃ ĐƯỢC CHUYỂN ĐẾN NHÂN VIÊN"
        )

        color = "#0d9488"

    elif waiting:

        message = "AI ĐANG XỬ LÝ YÊU CẦU"

        color = "#0891b2"

    else:

        message = "KÊNH ĐIỀU PHỐI AI — NHÂN VIÊN"

        color = "#64748b"

    fraction = max(
        0.0,
        min(1.0, fraction),
    )

    start_x = 100 + 800 * fraction

    end_x = min(
        900,
        start_x + (
            800 * REFRESH_SEC / TRANSFER_SEC
        ),
    )

    token = ""

    if flight:

        token = f"""
        <g>

            <circle
                r="20"
                fill="#f59e0b"
                opacity=".18"
            />

            <circle
                r="15"
                fill="#d97706"
                stroke="white"
                stroke-width="2"
            />

            <path
                d="M-8 -5 H8 V6 H-8 Z
                   M-8 -5 L0 1 L8 -5"
                fill="none"
                stroke="white"
                stroke-width="1.8"
            />

            <animateMotion
                dur="{REFRESH_SEC}s"
                path="M{start_x} 51 H{end_x}"
                fill="freeze"
                repeatCount="1"
            />

        </g>
        """

    svg = f"""
    <svg
        xmlns="http://www.w3.org/2000/svg"
        viewBox="0 0 1000 88"
        preserveAspectRatio="none"
    >

        <rect
            x="1"
            y="1"
            width="998"
            height="86"
            rx="15"
            fill="#f1f5f9"
            stroke="#cbd5e1"
        />

        <text
            x="500"
            y="22"
            font-size="12"
            font-weight="700"
            letter-spacing="1.4"
            text-anchor="middle"
            fill="{color}"
        >
            {esc(message)}
        </text>

        <path
            d="M100 51 H900"
            stroke="{color}"
            stroke-width="2.5"
            stroke-dasharray="8 6"
            fill="none"
        />

        <circle
            cx="100"
            cy="51"
            r="9"
            fill="#0891b2"
        />

        <circle
            cx="900"
            cy="51"
            r="9"
            fill="#d97706"
        />

        <text
            x="28"
            y="55"
            fill="#0e7490"
            font-size="13"
            font-weight="700"
        >
            AI
        </text>

        <text
            x="925"
            y="55"
            fill="#b45309"
            font-size="12"
            font-weight="700"
        >
            STAFF
        </text>

        {token}

    </svg>
    """

    return frame_html(svg)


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
        "Dữ liệu của truy vấn đang xem. "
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
            f"{record['timestamp']} · "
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
                "Kiến trúc: "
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
                        disabled=is_sending,
                    )

                    # Vị trí xuất phát của bức thư phản hồi.
                    st.markdown(
                        f'<div id="ehrag-reply-{esc(tid)}"></div>',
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
        calc(100dvh - 230px),
        1000px
    ) !important;

    max-height: clamp(
        280px,
        calc(100dvh - 230px),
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
            if (!rect) {
                return;
            }

            reveal(customerScroll, rect);

            rect = architectureRect();

            if (!rect) return;

            start = rectCenter(rect);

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

        envelope.animate(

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

    if elapsed < RETURN_SEC:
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

        st.caption(
            f"Backend: {record['latency']:.2f} giây"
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
            "id": record["id"] + "-diagram",
            "kind": "diagram",
        }

        if state["flight"]:

            elapsed = (
                time.monotonic()
                - playback["started"]
            )

            flow_duration = (
                len(state["route"]) * STEP_SEC
            )

            remaining = (
                flow_duration
                + TRANSFER_SEC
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
            RETURN_SEC - elapsed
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

    st.markdown(
        """
        <div class="hero">

            <div class="eyebrow">
                INT3501 · NHÓM 1 · SERVICE INTELLIGENCE
            </div>

            <h1>EH-RAG Live Service Lab</h1>

            <p>
                Evidence-aware Hybrid Retrieval-Augmented
                Generation
                &nbsp; | &nbsp;
                Human–AI Service Collaboration
            </p>

        </div>
        """,
        unsafe_allow_html=True,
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

    refresh_interval = (
        REFRESH_SEC
        if is_busy()
        else None
    )

    workspace = st.fragment(
        run_every=refresh_interval,
    )(live_workspace)

    workspace()

    st.caption(
        "EH-RAG · Nguyễn Hải Phong · "
        "Trần Anh Dũng · Nguyễn Tiến Mạnh"
        " | Trường Đại học Công nghệ – ĐHQGHN"
    )


if __name__ == "__main__":

    main()