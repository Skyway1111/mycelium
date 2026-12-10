# Mycelium Frontend

All user interfaces for `mycelium` live here, cleanly separated from the headless Rust/OpenCL engine in `src/`.

## Structure

```text
frontend/
├── gui/                    # Native desktop app (eframe / egui, compiled with default `gui` feature)
│   ├── mod.rs              # App shell, navigation, worker threads, schedule runner, drag-and-drop WR sync
│   ├── configure.rs        # Search builder: biome/sniper/preset pickers, per-channel/ULB/Lava tuning
│   ├── monitor.rs          # Live telemetry: throughput chart, GPU/channel cards, leaderboard, find feed
│   ├── records.rs          # Spreadsheet WR catalog vs personal bests (Overall, (0,0), Lava Sea)
│   ├── inspector.rs        # Interactive 2D biome map & exact MC-Measure / 3D Lava Sea inspector
│   ├── schedule.rs         # Automated multi-biome WR hunt queue with time budgets
│   ├── sessions.rs         # Past sessions browser, seed coverage ledger, `.log` import
│   ├── history.rs          # Persistence (`mycelium_gui_history.json`), presets & interval dedup
│   └── theme.rs            # Theme tokens, system font loader, biome RGB palette, shared widgets
└── web/                    # Single-file HTML/CSS/JS live dashboards (embedded in ALL builds)
    ├── dashboard.html      # Fleet (`--http`), Lava (`--http`), and multi-pod `mycelium dashboard`
    └── ulb_dashboard.html  # ULB Mushroom cluster dashboard (`mycelium ulb hunt --http`)
```

## How It Connects to the Backend

- **Desktop GUI (`frontend/gui/`)**: Mounted in `src/main.rs` via `#[cfg(feature = "gui")] #[path = "../frontend/gui/mod.rs"] mod gui;`. Communicates with `fleet`, `gpu_ulb`, and `gpu_lava` solely through `src/engine_control.rs` (`SearchControl` / `LiveSearchSnapshot`). Completely excluded from headless builds (`cargo build --release --no-default-features`).
- **Web Dashboards (`frontend/web/`)**: Embedded into `src/web_ui.rs` via `include_str!` and served over a zero-dependency `TcpListener` HTTP server in both desktop and headless builds.

## Launch Commands

```bash
# Native desktop GUI
cargo run --release -- gui

# Live browser dashboard alongside a headless hunt
./target/release/mycelium fleet --gpus all --large --http 0.0.0.0:8080

# Standalone multi-pod / offline log aggregator
./target/release/mycelium dashboard --http 127.0.0.1:8088 --log pod0=fleet_lb_pod0.log
```
