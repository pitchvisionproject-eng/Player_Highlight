# Cricket Player Highlight Studio

Targeted, scoreboard-driven automatic cricket player highlight generator.

## Workflow
1. **Upload Video / Paste YouTube URL / Select Local File**
2. **Enter Target Player Name**, choose **Batter** or **Bowler**, and set default **Pre-Event** & **Post-Event** seconds.
3. **Automatic Scoreboard Tracking & Early Stop**:
   - Dynamically locates the broadcast scoreboard (top, bottom, left, right, corners).
   - Starts from when the target player enters the field (`OPENING / ENTRY` for batters, `SPELL START` for bowlers).
   - Captures and labels **every event from the scoreboard** (`DOT BALL (0)`, `SINGLE (1)`, `DOUBLE (2)`, `TRIPLE (3)`, `FOUR (4)`, `SIX (6)`, `WIDE`, `NO BALL`, `BYE / LEG BYE`, `HALF-CENTURY (50)`, `CENTURY (100)`, `WICKET — CAUGHT / BOWLED / LBW / STUMPED`, `OUT — RUN OUT`, `MAIDEN OVER`, `OVER COMPLETED`).
   - **Batters**: stops processing immediately once dismissal is confirmed (wicket, catch, bowled, lbw, stumped, or run-out), skipping the rest of the video.
   - **Bowlers**: captures every single ball of every over they bowl while pausing during other bowlers' overs.
4. **Review & Edit Pre/Post Timing**: Preview each clip directly in the browser and tweak Pre/Post seconds individually or in bulk.
5. **One-Click Combine**: Combines all checked clips chronologically (Entry first, Dismissal last) with optional burned-in event label badges into one downloadable MP4 highlight reel.

## Quick Start

```bash
python run_server.py
```

Open `http://127.0.0.1:8000` in your browser.

## Running Tests

```bash
python -m pytest -q
```
