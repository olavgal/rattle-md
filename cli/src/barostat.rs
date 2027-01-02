//! Monte Carlo barostat: constant pressure for all CPU engines (`Chow and Ferguson 1995`, `Comput. Phys. Commun.` 91, 283, and
//! `Åqvist et al. 2004`, `Chem. Phys. Lett.` 384, 288).
//!
//! After each `every` steps, the barostat tries a different volume. All molecules move with the box, but their shape stays the same. The
//! Metropolis rule accepts the new volume `V'` with the probability `min(1, exp(-(dU + P dV - N kT ln(V' / V)) / kT))`. `N` is the number of
//! molecules. This gives the exact distribution for a constant pressure. The rule uses only the energy. Thus the mean pressure from the
//! virial is an independent test of the forces.

use crate::builder::whole_molecule;
use crate::engines::{Engine, copy_of, with_pme_grid};
use md::pme::next_smooth_even;
use md::rng::Rng;
use md::{BoxChange, System, Vec3};

/// The sides of the box that change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scaling {
    /// All sides change by the same factor.
    Isotropic,
    /// `X` and `Y` change by the same factor, and `Z` changes independently.
    SemiIsotropic,
    /// Each side changes independently.
    Anisotropic,
    /// Only `Z` changes, for example for an interface with a constant area.
    Z,
}

impl Scaling {
    /// The groups of sides that change together.
    fn groups(self) -> &'static [[bool; 3]] {
        match self {
            Scaling::Isotropic => &[[true, true, true]],
            Scaling::SemiIsotropic => &[[true, true, false], [false, false, true]],
            Scaling::Anisotropic => &[
                [true, false, false],
                [false, true, false],
                [false, false, true],
            ],
            Scaling::Z => &[[false, false, true]],
        }
    }
}

/// The accepted part of the moves that the barostat tries to get while it adapts the size of the moves.
const GOOD_PART: f64 = 0.45;
/// The number of moves between two changes of the size.
const ADAPT_EVERY: u32 = 10;

pub struct Barostat {
    /// The pressure in units of energy and volume.
    pressure: f64,
    /// `k T` of the thermostat.
    pub kt: f64,
    pub every: usize,
    scaling: Scaling,
    rng: Rng,
    /// For each group of sides: the largest change of the volume, divided by the volume, and the tried and accepted moves with this size.
    size: Vec<(f64, u32, u32)>,
    /// `true` during the equilibration: the size of the moves changes. Then the distribution is not exact.
    pub adapt: bool,
    /// The first atom and the number of atoms of each molecule.
    molecules: Vec<(usize, usize)>,
    /// For each atom, in the sequence of the bonds of its molecule: the atom, and an atom before it with a bond.
    joined: Vec<(usize, usize)>,
    pub tried: u64,
    pub accepted: u64,
    /// The sum of the changes of the potential energy.
    pub work: f64,
    /// The volume for the size of the moves, or zero before the first move.
    volume: f64,
    /// The distances between the lines of the PME grid at the start, or `None` before the first move.
    spacing: Option<[f64; 3]>,
}

impl Barostat {
    pub fn new(
        pressure: f64,
        kt: f64,
        every: usize,
        scaling: Scaling,
        [molecules, joined]: [Vec<(usize, usize)>; 2],
        seed: u64,
    ) -> Barostat {
        Barostat {
            pressure,
            kt,
            every,
            scaling,
            // The other random numbers use the same seed, thus this sequence must be different.
            rng: Rng::new(seed ^ 0x6261_726f_7374_6174),
            size: vec![(0.01, 0, 0); scaling.groups().len()],
            adapt: false,
            molecules,
            joined,
            tried: 0,
            accepted: 0,
            work: 0.0,
            volume: 0.0,
            spacing: None,
        }
    }

    /// Starts to count the moves again, for example after the equilibration.
    pub fn restart(&mut self) {
        (self.adapt, self.tried, self.accepted, self.work) = (false, 0, 0, 0.0);
        self.volume = 0.0;
    }

    /// The accepted part of the moves.
    pub fn part(&self) -> f64 {
        self.accepted as f64 / (self.tried as f64).max(1.0)
    }

    /// The positions after the change of the box, and the largest distance between an atom and the center of its molecule. Each molecule moves
    /// with its center of mass. An atom that was `n` box lengths from its molecule is then `n` new box lengths from it.
    fn moved(&self, system: &System, r: &[Vec3], new: Vec3) -> (Vec<Vec3>, f64) {
        let old = system.params().box_len;
        let (mut out, mut whole, mut radius) = (r.to_vec(), Vec::new(), 0.0_f64);
        for &(base, len) in &self.molecules {
            // The molecule can be on the two sides of the box.
            whole_molecule(&self.joined[base..base + len], r, old, &mut whole);
            let (mut mass, mut center) = (0.0, Vec3::new(0.0, 0.0, 0.0));
            for i in base..base + len {
                let place = whole[i - base];
                mass += system.mass_of(i);
                center += place * system.mass_of(i);
            }
            let center = if mass > 0.0 { center / mass } else { r[base] };
            let to = Vec3::new(
                center.x * new.x / old.x,
                center.y * new.y / old.y,
                center.z * new.z / old.z,
            );
            for (a, place) in out[base..base + len].iter_mut().zip(&whole) {
                radius = radius.max((*place - center).norm_sq());
                let images = |place: f64, r: f64, l: f64| ((place - r) / l).round();
                let n = Vec3::new(
                    images(place.x, a.x, old.x) * new.x,
                    images(place.y, a.y, old.y) * new.y,
                    images(place.z, a.z, old.z) * new.z,
                );
                *a = *place + (to - center) - n;
            }
        }
        (out, radius.sqrt())
    }

    /// Tries one change of the volume. If the barostat accepts it, `system` and `engine` have the new box. `before` is the potential energy of
    /// the present state.
    pub fn attempt(
        &mut self,
        system: &mut System,
        engine: &mut Box<dyn Engine>,
        before: f64,
    ) -> Result<bool, String> {
        let groups = self.scaling.groups();
        let k = if groups.len() > 1 {
            (self.rng.next_u64() % groups.len() as u64) as usize
        } else {
            0
        };
        let (size, _, _) = self.size[k];
        let old = system.params().box_len;
        let volume = old.x * old.y * old.z;
        // The distribution of the change of the volume is the same for all volumes, as the Metropolis rule needs.
        let change =
            size * (2.0 * self.rng.next_unit_open_zero() - 1.0) * self.start_volume(volume);
        let ratio = (volume + change) / volume;
        self.tried += 1;
        let good = ratio > 0.0 && self.accept(system, engine, before, groups[k], ratio)?;
        self.accepted += u64::from(good);
        if self.adapt {
            let (size, tried, accepted) = &mut self.size[k];
            *tried += 1;
            *accepted += u32::from(good);
            if *tried == ADAPT_EVERY {
                let part = f64::from(*accepted) / f64::from(*tried);
                *size = (*size * (1.0 + part - GOOD_PART).clamp(0.6, 1.5)).clamp(1e-6, 0.1);
                (*tried, *accepted) = (0, 0);
            }
        }
        Ok(good)
    }

    /// The grid of PME must stay the same, because the two energies of a move must have the same errors. But in a much larger box, its lines are
    /// too far apart. Thus `adapt` gives a grid with more lines. Without `adapt`, a box that is too large is an error.
    fn larger_grid(&mut self, system: &System, new: Vec3) -> Result<Option<[usize; 3]>, String> {
        let Some(pme) = system.pme_params() else {
            return Ok(None);
        };
        let (old, grid) = (system.params().box_len, pme.grid_n);
        let apart =
            |l: Vec3, n: [usize; 3]| [l.x / n[0] as f64, l.y / n[1] as f64, l.z / n[2] as f64];
        let start = *self.spacing.get_or_insert(apart(old, grid));
        let now = apart(new, grid);
        let most = (0..3).fold(0.0, |m: f64, k| m.max(now[k] / start[k]));
        if self.adapt && most > 1.1 {
            let side = [new.x, new.y, new.z];
            let lines =
                |k: usize| next_smooth_even((side[k] / start[k]).ceil() as usize).max(grid[k]);
            return Ok(Some([lines(0), lines(1), lines(2)]));
        }
        if most > 1.25 {
            return Err("the box became too large for the PME grid (use more equil_steps, or a start density that is nearer)".to_string());
        }
        Ok(None)
    }

    /// The volume for the size of the moves. It is constant without `adapt`.
    fn start_volume(&mut self, volume: f64) -> f64 {
        if self.adapt || self.volume <= 0.0 {
            self.volume = volume;
        }
        self.volume
    }

    fn accept(
        &mut self,
        system: &mut System,
        engine: &mut Box<dyn Engine>,
        before: f64,
        sides: [bool; 3],
        ratio: f64,
    ) -> Result<bool, String> {
        let n = sides.iter().filter(|s| **s).count() as f64;
        let g = ratio.powf(1.0 / n);
        let old = system.params().box_len;
        // `cpu-f32` has an `f32` box. With such a box for all engines, all of them have the same energy.
        let side = |k: usize, l: f64| {
            if sides[k] {
                f64::from((l * g) as f32)
            } else {
                l
            }
        };
        let mut params = *system.params();
        params.box_len = Vec3::new(side(0, old.x), side(1, old.y), side(2, old.z));
        if params.cutoff > 0.5 * params.box_len.smallest() {
            return Err(format!(
                "the barostat makes the box too small for the cutoff {} (use more molecules)",
                params.cutoff
            ));
        }
        let new = params.box_len;
        let volumes = [old, new].map(|l| l.x * l.y * l.z);
        let (ratio, change) = (volumes[1] / volumes[0], volumes[1] - volumes[0]);
        let (at, radius) = self.moved(system, &engine.positions(), new);
        let grid = self.larger_grid(system, new)?;
        let charges = system.charges();
        let small = BoxChange {
            box_len: new,
            at: &at,
            radius,
            charges,
        };
        // Usually the lists of the engine are also correct for the new box. If not, a new engine calculates the energy.
        let same_engine = grid.is_none() && engine.change_box(&small);
        let next = |engine: &dyn Engine| {
            let r = at.iter().map(|r| r.wrap_box(new)).collect();
            let next = copy_of(system, r, engine.velocities(), params, false);
            match grid {
                Some(grid) => with_pme_grid(&next, grid),
                None => next,
            }
        };
        let (after, other) = if same_engine {
            (engine.metrics()?.potential_energy, None)
        } else {
            let next = next(engine.as_ref());
            let mut other = engine.with_box(&next)?;
            (other.metrics()?.potential_energy, Some((next, other)))
        };
        let energy = after - before;
        let molecules = self.molecules.len() as f64;
        let weight = energy + self.pressure * change - molecules * self.kt * ratio.ln();
        if !before.is_finite() {
            return Err(
                "the potential energy before a move of the barostat is not a number".to_string(),
            );
        }
        // `NaN` is not possible in the new box, for example if two atoms have the same position.
        let better = weight <= 0.0;
        if !after.is_finite()
            || !(better || self.rng.next_unit_open_zero() <= (-weight / self.kt).exp())
        {
            if same_engine {
                engine.end_change(true);
            }
            return Ok(false);
        }
        self.work += energy;
        let next = match other {
            Some((next, other)) => {
                *engine = other;
                next
            }
            None => {
                engine.end_change(false);
                next(engine.as_ref())
            }
        };
        *system = next;
        Ok(true)
    }
}
