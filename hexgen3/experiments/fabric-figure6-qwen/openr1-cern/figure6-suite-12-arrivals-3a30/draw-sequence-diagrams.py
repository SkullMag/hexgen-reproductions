"""Render the four request sequences for the FABRIC Figure 6 reproduction."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle


WIDTH = 630
INK = "#161616"
SERIF_FAMILIES = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
FONT = font_manager.FontProperties(
    fname=font_manager.findfont(font_manager.FontProperties(family=SERIF_FAMILIES))
)
ITALIC = font_manager.FontProperties(
    fname=font_manager.findfont(font_manager.FontProperties(family=SERIF_FAMILIES, style="italic"))
)
PAPER = {"facecolor": "white", "edgecolor": "none", "pad": 2}


@dataclass(frozen=True)
class Message:
    source: int
    destination: int
    label: str
    detail: str = ""
    collective: bool = False

    @property
    def height(self):
        return 31 if not self.detail else 39 + 12 * self.detail.count("\n")


def render(output_path, title, site, participants, sequence, notes):
    first_row = 112
    last_row = first_row + sum(24 if isinstance(row, str) else row.height for row in sequence)
    height = last_row + 30 + 15 * len(notes)
    fig = plt.figure(figsize=(WIDTH / 72, height / 72), facecolor="white", dpi=216)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, WIDTH), ylim=(height, 0))
    ax.set_axis_off()

    def write(x, y, value, size, *, va="center", font=FONT, paper=False, limit=None):
        label = ax.text(x, y, value, ha="center", va=va, fontsize=size,
                        fontproperties=font, color=INK,
                        linespacing=1.08, bbox=PAPER if paper else None, zorder=3)
        if limit is not None:
            renderer = fig.canvas.get_renderer()
            width = label.get_window_extent(renderer).width / (fig.dpi / 72)
            if width > limit:
                label.set_fontsize(size * limit / width)

    def arrow_tip(x, y, direction):
        ax.plot([x - direction * 6, x, x - direction * 6], [y - 5, y, y + 5],
                color=INK, linewidth=1.04, solid_capstyle="round", zorder=2)

    write(WIDTH / 2, 20, title, 22, limit=WIDTH - 24)
    write(WIDTH / 2, 42, site, 12.5, limit=WIDTH - 24)

    box_width = 140 if len(participants) == 4 else 166
    positions = (77, 236, 394, 553) if len(participants) == 4 else (98, 315, 532)
    for x, (name, host) in zip(positions, participants, strict=True):
        ax.add_patch(Rectangle((x - box_width / 2, 57), box_width, 47,
                               linewidth=1.1, edgecolor=INK, facecolor="white", zorder=2))
        write(x, 74, name, 16, limit=box_width - 10)
        write(x, 92, host, 11.25, limit=box_width - 10)
        ax.plot([x, x], [104, last_row + 9], color=INK, linewidth=.85,
                linestyle=(0, (5, 4)), zorder=0)

    y = first_row
    for row in sequence:
        if isinstance(row, str):
            write(WIDTH / 2, y + 12, row, 12, font=ITALIC, paper=True, limit=WIDTH - 28)
            y += 24
            continue

        x1, x2 = positions[row.source], positions[row.destination]
        center = (x1 + x2) / 2
        y += row.height
        ax.plot([x1, x2], [y, y], color=INK, linewidth=1.04, zorder=2)
        direction = 1 if x2 > x1 else -1
        arrow_tip(x2, y, direction)
        if row.collective:
            arrow_tip(x1, y, -direction)
        span = abs(x2 - x1) - 9
        label_y = y - 4
        if row.detail:
            write(center, y - 4, row.detail, 11.2, va="bottom", paper=True, limit=span)
            label_y -= 12 * (1 + row.detail.count("\n"))
        write(center, label_y, row.label, 14, va="bottom", paper=True, limit=span)

    for index, note in enumerate(notes):
        write(WIDTH / 2, last_row + 26 + 15 * index, note, 11.5, limit=WIDTH - 24)

    fig.savefig(output_path, facecolor="white")
    plt.close(fig)


def draw_all(output_dir):
    render(
        output_dir / "hexgen1.png", "A. HexGen-1 · Collocated pipeline",
        "GATECH FABRIC · three A30 GPUs",
        [
            ("Load generator", "gatech-w3 · CPU"), ("Stage 1 / HTTP", "gatech-w1 · layers 0–7"),
            ("Stage 2", "gatech-w2 · layers 8–15"), ("Stage 3", "gatech-w5 · layers 16–23"),
        ],
        [
            Message(0, 1, "POST /generate :8220", "Request ID, prompt IDs,\noutput budget"),
            Message(1, 2, "Batch broadcast", "IDs and lengths · Gloo/TCP"),
            Message(1, 3, "Same batch broadcast", "Request IDs, prompt IDs and lengths · Gloo/TCP"),
            "One prompt pass, then repeat the next four arrows for each remaining token",
            Message(1, 2, "BF16 activations", "NCCL/RDMA"),
            Message(2, 3, "BF16 activations", "NCCL/RDMA"),
            Message(3, 2, "Sampled token IDs", "int64 · NCCL broadcast"),
            Message(3, 1, "Same sampled token IDs", "int64 · NCCL broadcast"),
            "After the final token",
            Message(1, 0, "HTTP 200", "Full output IDs and timings"),
        ],
        [
            "Each stage keeps the KV for its own layers. Each activation hop carries 4 KiB per prompt token",
            "or 4 KiB per active sequence per decode step. Time both hops and the token broadcast.",
        ],
    )

    render(
        output_dir / "hexgen2.png", "B. HexGen-2 · Separate prefill and decode",
        "CERN FABRIC · one A40 and two A30 GPUs",
        [
            ("Load generator", "cern-w5 · CPU"), ("Prefill / HTTP", "cern-w1 · A40"),
            ("Decode head", "cern-w3 · A30 · 0–11"),
            ("Decode tail", "cern-w6 · A30 · 12–23"),
        ],
        [
            Message(0, 1, "POST /generate :8210", "Request ID, prompt IDs,\noutput budget"),
            "For each admitted batch",
            Message(1, 2, "Ready flag", "Gloo/TCP"),
            Message(2, 1, "Ready ACK", "Gloo/TCP"),
            Message(1, 3, "Ready flag", "Gloo/TCP"),
            Message(3, 1, "Ready ACK", "Gloo/TCP"),
            "All three ranks enter a Gloo barrier before the transfer",
            Message(1, 2, "KV shard · layers 0–11", "Header and first token\nNCCL/RDMA · 96 KiB/token"),
            Message(1, 3, "KV shard · layers 12–23", "Header and first token · NCCL/RDMA · 96 KiB/prompt token"),
            "All three ranks enter a second Gloo barrier after the transfer is queued",
            Message(2, 3, "Decode readiness vote", "Gloo/TCP · both ranks", collective=True),
            Message(2, 3, "Batch metadata", "Gloo/TCP"),
            "Repeat the next three arrows for each remaining decode step",
            Message(2, 3, "BF16 activations", "NCCL/RDMA · 4 KiB/sequence"),
            Message(3, 2, "Sampled token ID", "NCCL/RDMA · 8 B/sequence"),
            Message(2, 3, "Cache-epoch vote", "Gloo/TCP · between steps", collective=True),
            "After the final token",
            Message(2, 1, "POST /finish :8210", "Full output IDs and timings"),
            Message(1, 2, "HTTP 200 ACK"),
            Message(1, 0, "HTTP 200", "Full JSON result"),
        ],
        ["Time queueing, readiness, KV copy, the repeated decode hops, and the callback separately."],
    )

    render(
        output_dir / "hexgen3-admission.png", "C. HexGen-3 · HTTP and KV handoff",
        "CERN FABRIC · router and prefill share cern-w1",
        [
            ("Load generator", "cern-w5 · CPU"), ("HTTP router", "cern-w1 · :8300"),
            ("Prefill", "cern-w1 · A40"), ("Decode attention", "cern-w6 · A30"),
        ],
        [
            Message(0, 1, "POST /generate", "Request ID, prompt IDs,\nsampling settings"),
            "The router sends these two requests in parallel",
            Message(1, 2, "POST /generate :8301", "Prompt, sampling, bootstrap"),
            Message(1, 3, "POST /generate :8302", "Same payload, including bootstrap host, port and room"),
            "First connection to prefill only",
            Message(3, 2, "GET /route :9001", "Look up topology"),
            Message(2, 3, "HTTP reply", "TP and DP sizes"),
            Message(3, 2, "GET /route :9001", "Look up prefill rank"),
            Message(2, 3, "HTTP reply", "Prefill rank address and port"),
            Message(3, 2, "Register buffers", "Session, rank and addresses\nZeroMQ/TCP"),
            "For each request",
            Message(3, 2, "Send destination slots", "Room/session IDs, KV indices\naux slot · ZeroMQ/TCP"),
            Message(2, 3, "Write full prompt KV", "24 layers + first token\nMooncake RDMA, 192 KiB/tok"),
            Message(2, 3, "Transfer status", "Room ID, status and rank\nZeroMQ/TCP"),
            Message(2, 1, "Prefill HTTP result"),
            "The decode attention worker runs the exchange in panel D",
            Message(3, 1, "Decode HTTP result", "Full output IDs and metadata"),
            Message(1, 0, "HTTP 200", "Full decode result"),
        ],
        ["Time slot allocation, receiver readiness, KV copy, and transfer status separately."],
    )

    render(
        output_dir / "hexgen3-decode.png", "D. HexGen-3 · Decode attention and FFN",
        "CERN FABRIC · attention and FFN rank 1 share one A30",
        [
            ("Decode attention", "cern-w6 · A30"), ("FFN rank 0", "cern-w3 · A30"),
            ("FFN rank 1", "cern-w6 · same A30"),
        ],
        [
            "At each decode step, repeat this exchange for all 24 layers in each active microbatch",
            Message(0, 1, "BF16 FFN input", "StepMesh RDMA · 4 KiB/active token"),
            Message(1, 2, "Tensor shape and dtype", "NCCL broadcast"),
            Message(1, 2, "FFN readiness barrier", "Gloo/TCP · both ranks", collective=True),
            Message(1, 2, "BF16 FFN input", "NCCL/RDMA broadcast · 4 KiB/active token"),
            "Each FFN rank computes its MoE/FFN shard locally",
            Message(1, 2, "BF16 partial outputs", "NCCL/RDMA all-reduce · both ranks", collective=True),
            Message(1, 0, "Reduced BF16 FFN output", "StepMesh RDMA · 4 KiB/active token"),
            "After layer 24, attention samples locally and retains the KV cache",
        ],
        [
            "StepMesh and FFN collectives share the cern-w3 ↔ cern-w6 link. Time exposed waits on that link.",
            "Setup uses StepMesh at cern-w6:8123 and FFN rendezvous at cern-w3:29722.",
            "In the background, the decode worker pings the prefill bootstrap service.",
        ],
    )



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Directory for the four PNG panels")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    draw_all(args.output_dir)


if __name__ == "__main__":
    main()
