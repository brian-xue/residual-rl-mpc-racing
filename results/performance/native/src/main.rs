//! The plant in Rust, one function at a time, on states recorded from a lap. Written and called by results/performance/bench.py:
//!
//!     plant_bench <input file> <passes>
//!
//! Prints one JSON line per function with the time per call: median, smallest and largest pass.

use std::{collections::HashMap, hint::black_box, sync::Arc, time::Instant};

use pilot_core::{
    dynamics::{Plant, State, axle_forces, rk4, st_dynamics},
    geometry::{Boxes, Footprint, Geometry, Region},
    kernel::{Lap, LapConfig, LapMetrics},
    params::{Params, TireLaw},
    track::{Periodic, RefLine},
};

const REPEAT: usize = 20; // times over all states within a pass

fn pass<T>(
    name: &str,
    unit: &str,
    calls_per_interval: f64,
    n: usize,
    passes: usize,
    mut f: impl FnMut(usize) -> T,
) {
    let mut ns: Vec<f64> = (0..=passes)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..REPEAT {
                for i in 0..n {
                    black_box(f(black_box(i)));
                }
            }
            t.elapsed().as_nanos() as f64 / (REPEAT * n) as f64
        })
        .skip(1)
        .collect();
    report(name, unit, calls_per_interval, n, &mut ns);
}

fn report(name: &str, unit: &str, calls_per_interval: f64, n: usize, ns: &mut [f64]) {
    ns.sort_by(f64::total_cmp);
    println!(
        "{{\"group\": \"plant, Rust\", \"block\": \"{name}\", \"unit\": \"{unit}\", \"calls_per_step\": {calls_per_interval}, \"ns\": {:.3}, \"ns_min\": {:.3}, \"ns_max\": {:.3}, \"passes\": {}, \"inputs\": {n}}}",
        ns[ns.len() / 2],
        ns[0],
        ns[ns.len() - 1],
        ns.len()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&args[1]).expect("input file");
    let passes: usize = args[2].parse().unwrap();
    let mut lines = text.lines();
    let mut t: HashMap<String, Vec<f64>> = HashMap::new();
    while let (Some(head), Some(body)) = (lines.next(), lines.next()) {
        t.insert(
            head.split(' ').next().unwrap().into(),
            body.split_whitespace()
                .map(|x| x.parse().unwrap())
                .collect(),
        );
    }
    let col = |name: &str, width: usize, c: usize| -> Vec<f64> {
        t[name].iter().skip(c).step_by(width).copied().collect()
    };
    let q = &t["params"];
    let p = Params {
        mu: q[0],
        c_sf: q[1],
        c_sr: q[2],
        lf: q[3],
        lr: q[4],
        h: q[5],
        m: q[6],
        i_z: q[7],
        s_min: q[8],
        s_max: q[9],
        sv_min: q[10],
        sv_max: q[11],
        v_switch: q[12],
        a_max: q[13],
        v_min: q[14],
        v_max: q[15],
        mu0: q[16],
        shape_c: q[17],
        tire: TireLaw::Pacejka,
        stiffness_scales_with_mu: false,
        drive_split_front: None,
        brake_split_front: None,
        derate_peak: true,
    };
    let rows: Vec<(State, [f64; 2], usize)> = t["states"]
        .chunks(10)
        .map(|r| (r[..7].try_into().unwrap(), [r[7], r[8]], r[9] as usize))
        .collect();
    let n = rows.len();
    let length = t["length"][0];
    let s = col("line", 5, 0);
    let kappa = col("line", 5, 4);
    let periodic = |xp: Vec<f64>, fp: Vec<f64>| Periodic { length, xp, fp };
    let line = RefLine {
        x: col("line", 5, 1),
        y: col("line", 5, 2),
        psi: col("line", 5, 3),
        kappa_at: periodic(
            [s.clone(), vec![length]].concat(),
            [kappa.clone(), vec![kappa[0]]].concat(),
        ),
        kappa,
        s,
        length,
    };
    let plan = periodic(col("plan", 2, 0), col("plan", 2, 1));
    let rings: Vec<Vec<[f64; 2]>> = (0..)
        .map_while(|i| t.get(&format!("ring{i}")))
        .map(|r| r.chunks(2).map(|c| [c[0], c[1]]).collect())
        .collect();
    let w = &t["tires"];
    let z = &t["sizes"];
    let geo = Geometry {
        legal: Region::new(&rings, 1.0),
        walls: Boxes::new(
            t["walls"]
                .chunks(4)
                .map(|c| c.try_into().unwrap())
                .collect(),
            0.5,
        ),
        footprint: Footprint::new(
            [[w[0], w[1]], [w[2], w[3]], [w[4], w[5]], [w[6], w[7]]],
            z[0],
            z[1],
            z[2],
            z[3],
        ),
    };

    pass("tire forces", "state", 20.0, n, passes, |i| {
        axle_forces(&rows[i].0, rows[i].1[1], &p)
    });
    pass("state derivative", "state", 20.0, n, passes, |i| {
        st_dynamics(&rows[i].0, rows[i].1, &p)
    });
    pass("RK4 step", "physics step", 5.0, n, passes, |i| {
        rk4(&rows[i].0, rows[i].1, 0.01, &p)
    });
    pass(
        "track limits and walls",
        "physics step",
        5.0,
        n,
        passes,
        |i| geo.check(rows[i].0[0], rows[i].0[1], rows[i].0[4], rows[i].0[2]),
    );
    pass(
        "projection on the line",
        "physics step",
        5.0,
        n,
        passes,
        |i| line.project(rows[i].0[0], rows[i].0[1], Some(rows[i].2 as i64)),
    );
    let at: Vec<f64> = rows.iter().map(|r| line.s[r.2]).collect();
    pass("planned speed", "call", 5.0, n, passes, |i| plan.at(at[i]));

    // five physics steps from every state, as LapKernel.advance runs them
    let mut lap = Lap {
        cfg: LapConfig {
            dt: 0.01,
            n_sub: 5,
            t_max: 1e12,
            kv: 3.0,
            a_max: p.a_max,
            ell_ax: 4.0,
            ell_ay: 5.0,
            sv_max: p.sv_max,
            spin_beta_max: Some(1.0),
            own_env: false,
            max_episode_steps: i64::MAX,
        },
        plant: Plant {
            x: rows[0].0,
            steer_buffer: vec![0.0, 0.0],
            dt: 0.01,
            params: p.clone(),
        },
        geo: Arc::new(geo),
        refl: Arc::new(line),
        vplan: plan,
        servo_pending: [0.0, 0.0],
        st: rows[0].0,
        t: 0.0,
        step: 0,
        env_step: 0,
        s: 0.0,
        e_y: 0.0,
        e_psi: 0.0,
        v: 0.0,
        vp: 0.0,
        i_g: 0,
        s_prev: 0.0,
        progress: 0.0,
        off_in_interval: 0,
        tires_in: [true; 4],
        metrics: LapMetrics::default(),
        outcome: None,
        done: false,
        delta_cmd: 0.0,
        a_mpc: None,
        a_res: 0.0,
        push: None,
    };
    let empty = {
        let t = Instant::now();
        for _ in 0..100_000 {
            black_box(Instant::now().elapsed());
        }
        t.elapsed().as_nanos() as f64 / 1e5 / 2.0 // of the two readings, about one lies inside the time taken
    };
    let mut ended = 0;
    let mut ns: Vec<f64> = (0..=passes)
        .map(|_| {
            let mut sum = 0.0;
            for (x, u, i) in &rows {
                (
                    lap.i_g,
                    lap.s_prev,
                    lap.progress,
                    lap.done,
                    lap.outcome,
                    lap.step,
                ) = (*i, at[0], 0.0, false, None, 0);
                lap.servo_pending = [u[0], u[0]];
                lap.plant.steer_buffer = vec![u[0], u[0]];
                lap.displace(*x);
                lap.progress = 0.0;
                (lap.done, lap.outcome) = (false, None);
                let t = Instant::now();
                black_box(lap.advance(x[2], Some(u[1]), 0.0, None));
                sum += t.elapsed().as_nanos() as f64 - empty;
                ended += lap.done as usize;
            }
            sum / n as f64
        })
        .skip(1)
        .collect();
    assert_eq!(ended, 0, "a lap ended in the middle of the benchmark");
    report("5 physics steps", "interval", 1.0, n, &mut ns);
}
