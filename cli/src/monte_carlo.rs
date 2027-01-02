//! Monte Carlo moves for the start positions.
//!
//! Each move puts one molecule at a new place with a new direction. The bonds and angles of the molecule stay the same. The Metropolis rule
//! accepts the move with the probability `min(1, exp(-dU / kT))`. All sizes of a move have a fixed probability, thus the opposite move is
//! equally possible, and the positions go to the Boltzmann distribution of the temperature.
//!
//! The energy contains the Lennard-Jones potential of the input. For charges, it contains a reaction field (`Tironi et al. 1995`,
//! `J. Chem. Phys.` 102, 5451) with an infinite dielectric constant and not PME. This is sufficient for a start.

use crate::builder::whole_molecule;
use md::potential::spline_tail;
use md::rng::Rng;
use md::topology::{Torsion, TypeId, eval_dihedral};
use md::{LjSpline, Vec3};
use std::collections::HashMap;

/// The largest and the smallest size of a move, in units of the largest `sigma`.
const MOVES: (f64, f64) = (1.0, 0.02);
/// The program stops if the number of bad pairs does not become smaller in this number of rounds.
const PATIENCE: usize = 50;
/// The number of rounds after the last bad pair, for the molecules that moved.
const RELAX_ROUNDS: usize = 20;
/// The largest LJ energy of a good pair of atoms, in units of `epsilon + kT`. At equilibrium, a larger energy is very rare.
const STRONG: f64 = 20.0;

/// The Lennard-Jones values of all pairs of types.
pub struct PairLj {
    /// `sigma` and the square root of `epsilon` of each type. A type without LJ has the value zero for `epsilon`.
    pub types: Vec<(f64, f64)>,
    pub geometric: bool,
    /// `sigma` and `epsilon` of the pairs in `[ nonbond_params ]`, for the types `i <= j`.
    pub own: HashMap<(usize, usize), (f64, f64)>,
}

impl PairLj {
    /// `sigma` and `epsilon` of a pair. They are zero for a pair without LJ.
    pub fn of(&self, i: usize, j: usize) -> (f64, f64) {
        if !self.own.is_empty()
            && let Some(&(s, e)) = self.own.get(&(i.min(j), i.max(j)))
        {
            return if e > 0.0 { (s, e) } else { (0.0, 0.0) };
        }
        let (a, b) = (self.types[i], self.types[j]);
        if a.1 <= 0.0 || b.1 <= 0.0 {
            (0.0, 0.0)
        } else if self.geometric {
            ((a.0 * b.0).sqrt(), a.1 * b.1)
        } else {
            (0.5 * (a.0 + b.0), a.1 * b.1)
        }
    }

    /// The largest `sigma` and the largest `epsilon`.
    fn largest(&self) -> (f64, f64) {
        let types = self.types.iter().filter(|t| t.1 > 0.0);
        let all = types.map(|t| (t.0, t.1 * t.1));
        let own = self.own.values().copied().filter(|p| p.1 > 0.0);
        all.chain(own)
            .fold((0.0, 0.0), |m, p| (p.0.max(m.0), p.1.max(m.1)))
    }
}

/// The values of a mixture that do not change.
pub struct Mixture<'a> {
    pub box_len: Vec3,
    /// The first atom and the number of atoms of each molecule.
    pub spans: &'a [(usize, usize)],
    /// For each atom, in the sequence of the bonds of its molecule: the atom, and an atom before it with a bond.
    pub joined: &'a [(usize, usize)],
    pub types: &'a [TypeId],
    pub masses: &'a [f64],
    pub charges: &'a [f64],
    pub pairs: &'a PairLj,
    /// `sigma` of the first type with LJ.
    pub sigma: f64,
}

/// The energy for the Metropolis rule.
#[derive(Clone, Copy)]
pub struct Rule {
    pub kt: f64,
    pub cutoff: f64,
    pub spline: Option<LjSpline>,
    /// The Coulomb constant, or zero for a system without electrostatics.
    pub coulomb: f64,
}

/// What the moves did.
#[derive(Clone, Copy, Debug, Default)]
pub struct Report {
    /// The number of pairs of molecules with an overlap before the moves, and after them.
    pub overlaps: (usize, usize),
    /// The number of molecules that the program tried to move.
    pub molecules: usize,
    pub tried: u64,
    pub accepted: u64,
}

impl Report {
    /// The part of the moves that the Metropolis rule accepted.
    fn part(&self) -> f64 {
        self.accepted as f64 / (self.tried as f64).max(1.0)
    }

    pub fn json(&self) -> String {
        format!(
            "{{\"overlaps\":{},\"overlaps_after\":{},\"molecules\":{},\"accepted\":{:.4}}}",
            self.overlaps.0,
            self.overlaps.1,
            self.molecules,
            self.part()
        )
    }

    pub fn text(&self) -> String {
        format!(
            "Monte Carlo moves for {} molecules | overlaps {} -> {} | accepted {:.1} %",
            self.molecules,
            self.overlaps.0,
            self.overlaps.1,
            100.0 * self.part()
        )
    }
}

/// One atom in a cell. The position is also here, because then the program reads the memory in sequence.
#[derive(Clone, Copy)]
struct Site {
    r: Vec3,
    atom: u32,
    molecule: u32,
}

/// The atoms in cells. A cell is as long as one half of `reach` or longer, thus the pairs are in the two nearest cells on each side.
struct Cells {
    sides: Vec3,
    inverse: Vec3,
    reach_sq: f64,
    n: [usize; 3],
    members: Vec<Vec<Site>>,
}

impl Cells {
    fn new(box_len: Vec3, reach: f64, atoms: usize) -> Cells {
        let n_max = (atoms as f64).cbrt().ceil().max(1.0);
        let sides = [box_len.x, box_len.y, box_len.z];
        let n = sides.map(|l| (2.0 * l / reach).floor().clamp(1.0, n_max) as usize);
        Cells {
            sides: box_len,
            inverse: Vec3::new(1.0 / box_len.x, 1.0 / box_len.y, 1.0 / box_len.z),
            reach_sq: reach * reach,
            n,
            members: vec![Vec::new(); n[0] * n[1] * n[2]],
        }
    }

    fn place(&self, r: Vec3) -> [usize; 3] {
        let x = [
            r.x * self.inverse.x,
            r.y * self.inverse.y,
            r.z * self.inverse.z,
        ];
        std::array::from_fn(|k| {
            (((x[k] - x[k].floor()) * (self.n[k] as f64)) as usize).min(self.n[k] - 1)
        })
    }

    fn index(&self, c: [usize; 3]) -> usize {
        (c[0] * self.n[1] + c[1]) * self.n[2] + c[2]
    }

    fn of(&self, r: Vec3) -> usize {
        self.index(self.place(r))
    }

    /// Calls `f` with each atom of a different molecule that is nearer to `r` than `reach`, and with the squared distance.
    fn near(&self, r: Vec3, molecule: u32, mut f: impl FnMut(usize, f64)) {
        let c = self.place(r);
        // With a small number of cells along a side, each of them comes only one time.
        let side = |k: usize| {
            let n = self.n[k];
            let all: [usize; 5] = std::array::from_fn(|i| (c[k] + n * 2 + i - 2) % n);
            (if n < 5 { [0, 1, 2, 3, 4] } else { all }, n.min(5))
        };
        let image = |d: f64, l: f64, inverse: f64| d - l * (d * inverse).round_ties_even();
        let (l, inv) = (self.sides, self.inverse);
        let (x, y, z) = (side(0), side(1), side(2));
        for &a in &x.0[..x.1] {
            for &b in &y.0[..y.1] {
                for &d in &z.0[..z.1] {
                    for s in &self.members[self.index([a, b, d])] {
                        let dx = image(r.x - s.r.x, l.x, inv.x);
                        let dy = image(r.y - s.r.y, l.y, inv.y);
                        let dz = image(r.z - s.r.z, l.z, inv.z);
                        let r2 = dx * dx + dy * dy + dz * dz;
                        if r2 < self.reach_sq && s.molecule != molecule {
                            f(s.atom as usize, r2);
                        }
                    }
                }
            }
        }
    }
}

impl Mixture<'_> {
    fn molecule_of_each_atom(&self) -> Vec<u32> {
        let mut mol_of = vec![0u32; self.types.len()];
        for (m, &(base, len)) in self.spans.iter().enumerate() {
            mol_of[base..base + len].fill(m as u32);
        }
        mol_of
    }

    /// Two atoms with a smaller distance overlap.
    fn limit(&self, sigma: f64) -> f64 {
        if sigma > 0.0 {
            0.5 * sigma
        } else {
            0.05 * self.sigma
        }
    }

    /// The largest limit of all pairs.
    fn overlap_reach(&self) -> f64 {
        (0.5 * self.pairs.largest().0).max(0.05 * self.sigma)
    }

    /// The first pair of atoms of different molecules that overlap, with their distance and the limit.
    pub fn first_overlap(&self, r: &[Vec3]) -> Option<(usize, usize, f64, f64)> {
        let mol_of = self.molecule_of_each_atom();
        let mut cells = Cells::new(self.box_len, self.overlap_reach(), r.len());
        for i in 0..r.len() {
            if self.masses[i] <= 0.0 {
                continue;
            }
            let mut found = None;
            cells.near(r[i], mol_of[i], |j, r2| {
                let sigma = self
                    .pairs
                    .of(self.types[i] as usize, self.types[j] as usize)
                    .0;
                let limit = self.limit(sigma);
                if found.is_none() && r2 < limit * limit {
                    found = Some((j, i, r2.sqrt(), limit));
                }
            });
            if found.is_some() {
                return found;
            }
            let c = cells.of(r[i]);
            cells.members[c].push(Site {
                r: r[i],
                atom: i as u32,
                molecule: mol_of[i],
            });
        }
        None
    }
}

/// The state of the Monte Carlo moves.
struct Moves<'a> {
    mix: &'a Mixture<'a>,
    rule: Rule,
    mol_of: Vec<u32>,
    cells: Cells,
    r: &'a mut [Vec3],
    v: &'a mut [Vec3],
    rng: Rng,
    largest: f64,
    /// The energy of a pair at the limit of an overlap. It is larger than all other energies.
    wall: f64,
    /// The smallest LJ energy of a pair that is not good for a start.
    strong: f64,
    /// New positions and velocities of one molecule.
    trial: Vec<(Vec3, Vec3)>,
    /// The positions of one molecule without the jumps at the sides of the box.
    whole: Vec<Vec3>,
    report: Report,
}

impl Moves<'_> {
    /// The Lennard-Jones energy of a pair of atoms at the squared distance `r2`. For an overlap, it is `wall` or larger.
    fn lj(&self, i: usize, j: usize, r2: f64) -> f64 {
        let mix = self.mix;
        let (sigma, epsilon) = mix.pairs.of(mix.types[i] as usize, mix.types[j] as usize);
        let limit = mix.limit(sigma);
        if r2 < limit * limit {
            // The energy becomes smaller with the distance, thus the atoms can go out of the overlap.
            return self.wall * (2.0 - r2.sqrt() / limit);
        }
        let rc2 = self.rule.cutoff * self.rule.cutoff;
        if r2 >= rc2 || epsilon <= 0.0 {
            return 0.0;
        }
        let full = |r2: f64| {
            let s2 = sigma * sigma / r2;
            let s6 = s2 * s2 * s2;
            4.0 * epsilon * (s6 * s6 - s6)
        };
        match &self.rule.spline {
            Some(sp) if r2 >= sp.r_s_sq => spline_tail(r2, sp).1,
            Some(_) => full(r2),
            None => full(r2) - full(rc2),
        }
    }

    /// The energy of a pair of atoms at the squared distance `r2`.
    fn pair(&self, i: usize, j: usize, r2: f64) -> f64 {
        let u = self.lj(i, j, r2);
        let qq = self.rule.coulomb * self.mix.charges[i] * self.mix.charges[j];
        let rc = self.rule.cutoff;
        if qq == 0.0 || u >= self.wall || r2 >= rc * rc {
            return u;
        }
        // The energy and the force of the charges are zero at the cutoff.
        u + qq * (1.0 / r2.sqrt() + (0.5 * r2 / (rc * rc) - 1.5) / rc)
    }

    /// The energy of atom `i` at the position `r` with all atoms of other molecules.
    fn atom(&self, i: usize, r: Vec3) -> f64 {
        let mut u = 0.0;
        self.cells
            .near(r, self.mol_of[i], |j, r2| u += self.pair(i, j, r2));
        u
    }

    /// The molecules that have a bad pair of atoms with molecule `m`: an overlap, or also a large LJ energy if `strong` is `true`.
    fn bad(&self, m: usize, strong: bool, found: &mut Vec<usize>) {
        let (base, len) = self.mix.spans[m];
        let largest = if strong { self.strong } else { self.wall };
        found.clear();
        for i in (base..base + len).filter(|&i| self.mix.masses[i] > 0.0) {
            self.cells.near(self.r[i], m as u32, |j, r2| {
                if self.mix.masses[j] > 0.0 && self.lj(i, j, r2) >= largest {
                    found.push(self.mol_of[j] as usize);
                }
            });
        }
        found.sort_unstable();
        found.dedup();
    }

    /// Tries to move molecule `m`, and turns it if it has more than one atom.
    fn attempt(&mut self, m: usize) {
        let (base, len) = self.mix.spans[m];
        let size = MOVES.0 * (MOVES.1 / MOVES.0).powf(self.rng.next_unit_open_zero());
        let length = size * self.largest;
        let mut side = || length * (2.0 * self.rng.next_unit_open_zero() - 1.0);
        let shift = Vec3::new(side(), side(), side());
        let turn = (len > 1).then(|| {
            let axis = Vec3::new(
                self.rng.next_normal(),
                self.rng.next_normal(),
                self.rng.next_normal(),
            );
            let angle = size * std::f64::consts::PI * (2.0 * self.rng.next_unit_open_zero() - 1.0);
            Turn::new(axis / axis.norm().max(1e-18), angle)
        });

        // The atoms of one molecule can be on opposite sides of the box.
        let joined = &self.mix.joined[base..base + len];
        whole_molecule(joined, self.r, self.mix.box_len, &mut self.whole);
        self.trial.clear();
        let (mut mass, mut center, mut momentum) =
            (0.0, Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0));
        for (i, &r) in (base..base + len).zip(&self.whole) {
            self.trial.push((r, self.v[i]));
            let m = self.mix.masses[i];
            mass += m;
            center += r * m;
            momentum += self.v[i] * m;
        }
        if mass > 0.0 {
            center = center / mass;
            momentum = momentum / mass;
        } else {
            center = self.trial[0].0;
        }
        for (k, (r, v)) in self.trial.iter_mut().enumerate() {
            if let Some(turn) = &turn {
                *r = center + turn.apply(*r - center);
                // The velocity of the center stays the same. The velocities in the molecule turn with it, as rigid molecules need.
                if self.mix.masses[base + k] > 0.0 {
                    *v = momentum + turn.apply(*v - momentum);
                }
            }
            *r = (*r + shift).wrap_box(self.mix.box_len);
        }

        let mut change = 0.0;
        for k in 0..len {
            change += self.atom(base + k, self.trial[k].0) - self.atom(base + k, self.r[base + k]);
        }
        self.report.tried += 1;
        let good = change <= 0.0
            || (self.rule.kt > 0.0
                && self.rng.next_unit_open_zero() <= (-change / self.rule.kt).exp());
        if !good {
            return;
        }
        self.report.accepted += 1;
        for k in 0..len {
            let (i, (r, v)) = (base + k, self.trial[k]);
            let (old, new) = (self.cells.of(self.r[i]), self.cells.of(r));
            let members = &mut self.cells.members[old];
            if let Some(at) = members.iter().position(|s| s.atom as usize == i) {
                if old == new {
                    members[at].r = r;
                } else {
                    let mut site = members.swap_remove(at);
                    site.r = r;
                    self.cells.members[new].push(site);
                }
            }
            self.r[i] = r;
            self.v[i] = v;
        }
    }

    /// The number of pairs of molecules in `active` that have a bad pair of atoms. Their partners also become active.
    fn count(&self, active: &mut Vec<usize>, chosen: &mut [bool], strong: bool) -> usize {
        let (mut pairs, mut found) = (0, Vec::new());
        // The list can become longer in this loop.
        let mut k = 0;
        while k < active.len() {
            self.bad(active[k], strong, &mut found);
            pairs += found.len();
            for &m in &found {
                if !chosen[m] {
                    chosen[m] = true;
                    active.push(m);
                }
            }
            k += 1;
        }
        // Each pair was found from its two sides.
        pairs / 2
    }

    /// Moves the active molecules until there is no bad pair, or until their number does not become smaller.
    fn relax(&mut self, active: &mut Vec<usize>, chosen: &mut [bool], strong: bool) {
        let (mut best, mut rounds) = (usize::MAX, 0);
        while rounds < PATIENCE {
            let pairs = self.count(active, chosen, strong);
            if pairs == 0 {
                break;
            }
            rounds += 1;
            if pairs < best {
                (best, rounds) = (pairs, 0);
            }
            for &m in active.iter() {
                self.attempt(m);
            }
        }
    }

    /// If molecules overlap, moves them and all molecules with a large LJ energy. If that is not sufficient, all molecules move.
    fn remove_overlaps(&mut self) {
        let mut all: Vec<usize> = (0..self.mix.spans.len()).collect();
        let mut chosen = vec![true; all.len()];
        let overlaps = self.count(&mut all, &mut chosen, false);
        self.report.overlaps = (overlaps, overlaps);
        if overlaps == 0 {
            return;
        }
        let mut found = Vec::new();
        let mut active = all.clone();
        active.retain(|&m| {
            self.bad(m, true, &mut found);
            chosen[m] = !found.is_empty();
            chosen[m]
        });
        self.relax(&mut active, &mut chosen, true);
        chosen.fill(true);
        self.report.overlaps.1 = self.count(&mut all, &mut chosen, false);
        if self.report.overlaps.1 > 0 {
            active = all.clone();
            self.relax(&mut active, &mut chosen, false);
            self.report.overlaps.1 = self.count(&mut all, &mut chosen, false);
        }
        for _ in 0..RELAX_ROUNDS {
            for &m in &active {
                self.attempt(m);
            }
        }
        self.report.molecules = active.len();
    }
}

/// Removes the overlaps of the molecules, and then tries to move each molecule `sweeps` times. The bonds, the angles, the kinetic energy and
/// the total momentum do not change. The same `seed` gives the same positions.
pub fn improve(
    mix: &Mixture,
    rule: Rule,
    sweeps: usize,
    seed: u64,
    r: &mut [Vec3],
    v: &mut [Vec3],
) -> Report {
    let (sigma, epsilon) = mix.pairs.largest();
    let largest = if sigma > 0.0 { sigma } else { mix.sigma };
    let reach = rule.cutoff.max(mix.overlap_reach());
    let mut cells = Cells::new(mix.box_len, reach, r.len());
    let mol_of = mix.molecule_of_each_atom();
    for (i, a) in r.iter().enumerate() {
        let c = cells.of(*a);
        cells.members[c].push(Site {
            r: *a,
            atom: i as u32,
            molecule: mol_of[i],
        });
    }
    let strong = STRONG * (epsilon + rule.kt);
    let wall = if strong > 0.0 { 1e5 * strong } else { 1.0 };
    let mut moves = Moves {
        mix,
        rule,
        mol_of,
        cells,
        r,
        v,
        // The start velocities use the same seed, thus this sequence must be different.
        rng: Rng::new(seed ^ 0x6d6f_6e74_6563_6172),
        largest,
        wall,
        strong: if strong > 0.0 { strong } else { wall },
        trial: Vec::new(),
        whole: Vec::new(),
        report: Report::default(),
    };
    moves.remove_overlaps();
    for _ in 0..sweeps {
        for m in 0..mix.spans.len() {
            moves.attempt(m);
        }
    }
    if sweeps > 0 {
        moves.report.molecules = mix.spans.len();
    }
    moves.report
}

/// The number of turns for each bond of a molecule, and the largest number of energy terms for all turns.
const TURNS: f64 = 300.0;
const MOST_TERMS: f64 = 1e9;

/// The values of one molecule that depend on its shape. The atom numbers start at zero.
pub struct Shape {
    pub bonds: Vec<(usize, usize)>,
    /// The pairs of atoms with LJ forces: their `sigma` and `epsilon`.
    pub pairs: Vec<(usize, usize, f64, f64)>,
    pub dihedrals: Vec<([usize; 4], Torsion)>,
    /// `sigma` of the first type with LJ.
    pub sigma: f64,
}

impl Shape {
    /// The atoms on one side of each bond that can turn. A bond in a ring cannot turn.
    fn sides(&self, n: usize) -> Vec<(usize, usize, Vec<usize>)> {
        let mut near = vec![Vec::new(); n];
        for &(i, j) in &self.bonds {
            near[i].push(j);
            near[j].push(i);
        }
        let mut out = Vec::new();
        for &(a, b) in &self.bonds {
            if near[a].len() < 2 || near[b].len() < 2 {
                continue;
            }
            let (mut seen, mut side) = (vec![false; n], vec![b]);
            seen[b] = true;
            let (mut k, mut ring) = (0, false);
            while k < side.len() {
                let from = side[k];
                for &c in &near[from] {
                    ring |= c == a && from != b;
                    if c != a && !seen[c] {
                        seen[c] = true;
                        side.push(c);
                    }
                }
                k += 1;
            }
            if !ring {
                out.push((a, b, side));
            }
        }
        out
    }

    fn energy(&self, r: &[Vec3], wall: f64) -> f64 {
        let mut u = 0.0;
        for &(i, j, sigma, epsilon) in &self.pairs {
            let r2 = (r[i] - r[j]).norm_sq();
            if epsilon > 0.0 {
                let s2 = sigma * sigma / r2.max(0.09 * sigma * sigma);
                let s6 = s2 * s2 * s2;
                u += 4.0 * epsilon * (s6 * s6 - s6);
            } else {
                // Atoms without LJ must also have some distance, because their charges can attract.
                let limit = 0.4 * self.sigma;
                if r2 < limit * limit {
                    u += wall * (1.0 - r2.sqrt() / limit);
                }
            }
        }
        // The molecule is not in the periodic box here.
        let open = Vec3::new(1e9, 1e9, 1e9);
        for (atoms, torsion) in &self.dihedrals {
            u += eval_dihedral(atoms.map(|a| r[a]), torsion, open).1;
        }
        u
    }

    /// Turns parts of the molecule around its bonds, with the Metropolis rule and a temperature that decreases to `kt`. The result is the
    /// shape with the lowest energy. All bonds and angles stay the same.
    pub fn improve(&self, kt: f64, seed: u64, r: &mut [Vec3]) {
        let sides = self.sides(r.len());
        if sides.is_empty() {
            return;
        }
        let epsilon = self.pairs.iter().map(|p| p.3).fold(0.0, f64::max);
        let wall = 1e3 * (epsilon + kt);
        let terms = (self.pairs.len() + 10 * self.dihedrals.len()).max(1) as f64;
        let all = sides.len() as f64;
        let rounds = (MOST_TERMS / (terms * all)).clamp(3.0, TURNS) as usize;
        let mut rng = Rng::new(seed ^ 0x7368_6170_6573);
        let mut u = self.energy(r, wall);
        let (mut best, mut lowest) = (r.to_vec(), u);
        let mut trial = r.to_vec();
        for round in 0..rounds {
            let hot = 1.0 - (round as f64 + 1.0) / rounds as f64;
            let t = kt + 10.0 * (epsilon + kt) * hot * hot;
            for (a, b, side) in &sides {
                let largest = if rng.next_u64() % 2 == 0 {
                    std::f64::consts::PI
                } else {
                    0.3
                };
                let angle = largest * (2.0 * rng.next_unit_open_zero() - 1.0);
                let axis = r[*b] - r[*a];
                let turn = Turn::new(axis / axis.norm().max(1e-18), angle);
                trial.copy_from_slice(r);
                for &k in side {
                    trial[k] = r[*b] + turn.apply(r[k] - r[*b]);
                }
                let new = self.energy(&trial, wall);
                let good =
                    new <= u || (t > 0.0 && rng.next_unit_open_zero() <= ((u - new) / t).exp());
                if good {
                    r.copy_from_slice(&trial);
                    u = new;
                    if u < lowest {
                        lowest = u;
                        best.copy_from_slice(r);
                    }
                }
            }
        }
        r.copy_from_slice(&best);
    }
}

/// A turn around an axis.
#[derive(Clone, Copy)]
struct Turn {
    axis: Vec3,
    sin: f64,
    cos: f64,
}

impl Turn {
    /// `axis` has the length 1.
    fn new(axis: Vec3, angle: f64) -> Turn {
        let (sin, cos) = angle.sin_cos();
        Turn { axis, sin, cos }
    }

    fn apply(&self, a: Vec3) -> Vec3 {
        a * self.cos
            + self.axis.cross(a) * self.sin
            + self.axis * (self.axis.dot(a) * (1.0 - self.cos))
    }
}
