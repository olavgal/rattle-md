#!/usr/bin/env python3
"""Put timers in the parallel time loop of `cluster-f32`. Usage: `timers.py SRC`, with a copy of the source folder.

Thread 0 adds the time since the last mark to one part of the step. The waits at the barriers are separate parts. They give the
time that thread 0 has no work, because the other threads continue. With the timers, one thread also uses the parallel loop.
The program writes one line `TIMERS steps part=us ...` at the end, with the time for each step in microseconds.
"""

import os
import sys

PARTS = ["kick_drift", "settle_positions", "displacements_and_sort", "outer_list", "wait_1", "pair_forces", "spread", "wait_2", "fft_1", "fft_2", "fft_3", "gather", "wait_3", "force_sum", "copy_and_lists", "settle_velocities"]


def patch(text):
    """Give the source with the marks."""
    start = text.index("    pub fn run_nve_parallel(&mut self, steps: usize, n_threads: usize) -> StepMetrics")
    end = text.index("// Engine 2: Double-precision")
    head, body, tail = text[:start], text[start:end], text[end:]

    def put(anchor, mark, after=False, count=1, which=None):
        """Put a mark before or after an anchor. `which` selects one of `count` equal anchors."""
        nonlocal body
        assert body.count(anchor) == count, (body.count(anchor), anchor)
        parts = body.split(anchor)
        out = parts[0]
        for k, part in enumerate(parts[1:]):
            use = which is None or which == k
            code = f"if tid == 0 {{ lap({PARTS.index(mark)}); }}\n"
            out += (code if use and not after else "") + anchor + (code if use and after else "") + part
        body = out

    body = body.replace("if steps == 0 || n_threads <= 1 {", "if steps == 0 {", 1)
    body = body.replace(
        "let run_worker = |tid: usize| {",
        """let laps = std::sync::Mutex::new((std::time::Instant::now(), [0.0_f64; 16]));
        let lap = |k: usize| { let mut g = laps.lock().unwrap(); let now = std::time::Instant::now(); g.1[k] += (now - g.0).as_secs_f64(); g.0 = now; };
        let run_worker = |tid: usize| {""",
        1,
    )
    put("next_settle_p.store(0, Ordering::Relaxed);\n", "kick_drift", after=True)
    put("for wk in &workers {\n                            let w = wk.read().unwrap();\n                            if sim.mixed {", "settle_positions")
    put("                // Examine outer column AABBs", "displacements_and_sort")
    put("                // Phase 1: Parallel nonbonded forces", "outer_list")
    put("                    // Phase 1e: Parallel PME charge spread", "pair_forces")
    put("                        barrier.wait();\n\n                        // Phase 2a", "spread")
    for phase, wait in (("2a: Do PME Pass 1", "wait_2"), ("2b: Do PME Pass 2", "fft_1"), ("2c: Do PME Pass 3", "fft_2"), ("2d: Parallel PME force gather", "fft_3")):
        put(f"                        // Phase {phase}", wait)
    put("                } // Release the `sim` read lock on each thread.\n", "gather", after=True)
    put("                // Phase 3a: Sum forces", "wait_3")
    put("                // Phase 3b: Thread 0 writes", "force_sum")
    put("                // Apply parallel SETTLE velocity constraints", "copy_and_lists")
    put("                        sim.thermostat_step(0.0);\n", "settle_velocities", after=True)
    names = ", ".join(f'"{p}"' for p in PARTS)
    anchor = "        // The threads use the engine through a lock."
    assert body.count(anchor) == 1
    body = body.replace(
        anchor,
        f"""        {{ let g = laps.lock().unwrap(); let names = [{names}]; let mut s = format!("TIMERS {{}}", steps);
          for (n, t) in names.iter().zip(&g.1) {{ s.push_str(&format!(" {{}}={{:.3}}", n, 1.0e6 * t / steps as f64)); }} println!("{{s}}"); }}
{anchor}""",
    )
    return head + body + tail


def main():
    """Change the file in the copy of the source."""
    path = os.path.join(sys.argv[1], "md", "src", "cluster.rt")
    with open(path, encoding="utf-8") as fh:
        text = patch(fh.read())
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
