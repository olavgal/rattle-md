#!/usr/bin/env python3
"""Put timers in the parallel time loop of `cluster-f32`. Usage: `timers.py SRC`, with a copy of the source folder.

Thread 0 adds the time since the last mark to one part of the step. The parts `wait_*` show the time that thread 0 has no work.
The program writes one line `TIMERS part=us ...` at the end, with the time for each step in microseconds. The lines `THREAD k part=us ...`
give the same for the other threads. Some parts are only on thread 0. For the other threads, this time is a part of the next wait.
"""

import os
import sys

# The text after each part of the step, and the name of the part.
MARKS = [
    ('                // Phase 0: each thread calculates', "end_step"),
    ('                if has_settle {\n                    barrier.wait(tid);\n                    // SETTLE reads', "kick_drift"),
    ('                largest_move.fetch_max(', "settle_pos"),
    ('                if tid == 0 {\n                    let mut sim_guard = sim_lock.write();\n                    let sim: &mut Self = &mut *sim_guard;\n                    if count_step {\n                        sim.thermostat_step(0.0);\n                        count_step = false;', "moves"),
    ('                    for n in [&next_p1', "publish"),
    ('                        // The block of this thread gets the arrays', "sort"),
    ('                        // The clusters are new, thus each', "sort_join"),
    ('                // Phase 1: Parallel nonbonded', "outer_list"),
    # Thread 0 is one of the threads that do the PME part first. Then it calculates pairs.
    ('                        pme_barrier.wait(tid);\n\n                        // Phase 2a', "spread"),
    ('                        // Phase 2a', "wait_spread"),
    ('                        // Phase 2b', "fft1"),
    ('                        // Phase 2c', "fft2"),
    ('                        // Phase 2d', "fft3"),
    ('                        // Phase 1a', "gather"),
    ('                } // Release the `sim` read lock', "pairs"),
    ('                // Phase 3a: each thread', "wait_pairs"),
    ('                // The forces on the virtual sites go', "reduce"),
    ('                // Phase 3b: each thread keeps', "vsites"),
    ('                if !plan.ends_step(sub) {', "lists"),
    ('                // The thermostat and the removal of the total momentum use one thread', "settle_vel"),
]
CLOCK = """let laps: Vec<_> = (0..nt).map(|_| std::sync::Mutex::new((std::time::Instant::now(), [0.0_f64; 32]))).collect();
        let lap = |tid: usize, k: usize| {
            let mut g = laps[tid].lock().unwrap();
            let now = std::time::Instant::now();
            g.1[k] += (now - g.0).as_secs_f64();
            g.0 = now;
        };
        """


def patch(text):
    """Give the source with the marks."""
    start = text.index("    pub fn run_nve_parallel(&mut self, steps: usize, n_threads: usize) -> StepMetrics")
    end = text.index("// Engine 2: Double-precision")
    body = text[start:end]
    worker = "let run_worker = |tid: usize| {"
    body = body.replace(worker, CLOCK + worker, 1)
    for k, (anchor, _) in enumerate(MARKS):
        i = body.index(anchor)
        body = body[:i] + f"lap(tid, {k});\n" + body[i:]
    names = ", ".join(f'"{name}"' for _, name in MARKS)
    done = "        // The threads use the engine through a lock."
    assert body.count(done) == 1
    report = f"""        for (tid, l) in laps.iter().enumerate() {{
            let g = l.lock().unwrap();
            let mut s = if tid == 0 {{ String::from("TIMERS") }} else {{ format!("THREAD {{tid}}") }};
            for (n, t) in [{names}].iter().zip(&g.1) {{
                s.push_str(&format!(" {{}}={{:.1}}", n, 1.0e6 * t / steps as f64));
            }}
            println!("{{s}}");
        }}
"""
    return text[:start] + body.replace(done, report + done) + text[end:]


if __name__ == "__main__":
    path = os.path.join(sys.argv[1], "md", "src", "cluster.rt")
    with open(path, encoding="utf-8") as fh:
        source = patch(fh.read())
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(source)
