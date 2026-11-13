//! The flow-matching UniPC sampler that Wan's pipelines use: a multistep
//! predictor-corrector, of order 2, which walks a latent from noise to a
//! clean sample along the velocities a model predicts, in few steps.
//!
//! It works on the CPU in single precision, as PyTorch's scheduler does:
//! each step is a few multiply-adds over the latent, the model's run being
//! what takes the time.

/// The training schedule's timesteps, of which a sampler's are a selection.
const TRAIN_STEPS: usize = 1000;
/// The order of the multistep predictor and corrector.
const ORDER: usize = 2;

/// Flow-matching UniPC as Wan configures it: order 2, predicting the clean
/// sample, with the B(h) = e^h - 1 variant, the corrector on every step but
/// the first, the last step of order 1, and a final noise level of zero.
#[derive(Clone, Debug)]
pub struct Sampler {
    /// The noise levels, from the first step's to the last step's target,
    /// zero.
    sigmas: Vec<f32>,
    timesteps: Vec<i64>,
    step: usize,
    /// The model's predictions of the clean sample at the last two steps,
    /// the older first.
    predictions: [Option<Vec<f32>>; 2],
    /// The sample the last step started from, which the corrector revisits.
    last: Option<Vec<f32>>,
    /// The order the last step's predictor ran at.
    order: usize,
    /// The steps taken, up to the order: the multistep warm-up.
    warm: usize,
}

impl Sampler {
    /// A sampler of `steps` steps whose noise levels are shifted by `shift`
    /// towards noise, as Wan's are, by 5 for DreamID-V.
    pub fn new(steps: usize, shift: f64) -> Self {
        // The training schedule's highest and lowest noise levels, as
        // single precision holds them.
        let highest = f64::from((1.0 - 1.0 / TRAIN_STEPS as f64) as f32);
        let lowest = 0.0;
        let spacing = (lowest - highest) / steps as f64;
        let shifted: Vec<f64> = (0..steps)
            .map(|step| {
                let sigma = step as f64 * spacing + highest;
                shift * sigma / (1.0 + (shift - 1.0) * sigma)
            })
            .collect();
        Self {
            timesteps: shifted
                .iter()
                .map(|sigma| (sigma * TRAIN_STEPS as f64) as i64)
                .collect(),
            sigmas: shifted
                .iter()
                .map(|sigma| *sigma as f32)
                .chain([0.0])
                .collect(),
            step: 0,
            predictions: [None, None],
            last: None,
            order: 0,
            warm: 0,
        }
    }

    /// The model's timestep at each step, in thousandths of the way from
    /// data to noise.
    pub fn timesteps(&self) -> &[i64] {
        &self.timesteps
    }

    /// The noise level at each step, and at the end, zero.
    pub fn sigmas(&self) -> &[f32] {
        &self.sigmas
    }

    /// The steps taken so far.
    pub fn steps_taken(&self) -> usize {
        self.step
    }

    /// The timestep of the next step, or `None` once all are taken.
    pub fn timestep(&self) -> Option<i64> {
        self.timesteps.get(self.step).copied()
    }

    /// Takes the next step: from `sample`, the latent at this step's noise
    /// level, along `velocity`, the model's prediction at it, to the latent
    /// at the next step's, in place.
    ///
    /// # Panics
    ///
    /// Every step is taken, or `velocity` and `sample` differ in length.
    pub fn step(&mut self, velocity: &[f32], sample: &mut [f32]) {
        let step = self.step;
        assert!(step < self.timesteps.len(), "every step is taken");
        assert_eq!(velocity.len(), sample.len());
        let sigma = self.sigmas[step];
        let prediction: Vec<f32> = sample
            .iter()
            .zip(velocity)
            .map(|(x, v)| x - sigma * v)
            .collect();
        if step > 0
            && let Some(last) = &self.last
        {
            self.correct(&prediction, last, sample);
        }
        self.predictions = [self.predictions[1].take(), Some(prediction)];
        self.order = ORDER.min(self.timesteps.len() - step).min(self.warm + 1);
        self.last = Some(sample.to_vec());
        self.predict(sample);
        self.warm = (self.warm + 1).min(ORDER);
        self.step += 1;
    }

    /// The predictor: from `sample`, at this step's noise level, to the next
    /// step's.
    fn predict(&self, sample: &mut [f32]) {
        let step = self.step;
        let newest = self.predictions[1]
            .as_deref()
            .expect("this step's prediction");
        let (sigma_t, sigma_s0) = (self.sigmas[step + 1], self.sigmas[step]);
        let alpha_t = 1.0 - sigma_t;
        let h = lambda(sigma_t) - lambda(sigma_s0);
        let hh = -h;
        let h_phi_1 = hh.exp_m1();
        let b_h = hh.exp_m1();
        let ratio = sigma_t / sigma_s0;
        let base = alpha_t * h_phi_1;
        let residual = alpha_t * b_h;
        match (self.order, self.predictions[0].as_deref()) {
            (2, Some(older)) => {
                let rk = (lambda(self.sigmas[step - 1]) - lambda(sigma_s0)) / h;
                for ((x, m0), mi) in sample.iter_mut().zip(newest).zip(older) {
                    let d1 = (mi - m0) / rk;
                    *x = ratio * *x - base * m0 - residual * (0.5 * d1);
                }
            }
            _ => {
                for (x, m0) in sample.iter_mut().zip(newest) {
                    *x = ratio * *x - base * m0;
                }
            }
        }
    }

    /// The corrector: `sample`, which the last step predicted, recomputed
    /// from `last`, that step's start, with `prediction`, the model's at
    /// `sample`.
    fn correct(&self, prediction: &[f32], last: &[f32], sample: &mut [f32]) {
        let step = self.step;
        let m0 = self.predictions[1]
            .as_deref()
            .expect("the last step's prediction");
        let (sigma_t, sigma_s0) = (self.sigmas[step], self.sigmas[step - 1]);
        let alpha_t = 1.0 - sigma_t;
        let h = lambda(sigma_t) - lambda(sigma_s0);
        let hh = -h;
        let h_phi_1 = hh.exp_m1();
        let b_h = hh.exp_m1();
        let ratio = sigma_t / sigma_s0;
        let base = alpha_t * h_phi_1;
        let residual = alpha_t * b_h;
        let older = self.predictions[0].as_deref().filter(|_| self.order == 2);
        let rk = older.map(|_| (lambda(self.sigmas[step - 2]) - lambda(sigma_s0)) / h);
        let rhos = match rk {
            None => [0.0, 0.5],
            Some(rk) => {
                // UniC's coefficients: R rho = b, R's rows the powers of the
                // steps' ratios.
                let mut h_phi_k = h_phi_1 / hh - 1.0;
                let b1 = h_phi_k / b_h;
                h_phi_k = h_phi_k / hh - 0.5;
                let b2 = h_phi_k * 2.0 / b_h;
                solve([[1.0, 1.0], [rk, 1.0]], [b1, b2])
            }
        };
        for (i, x) in sample.iter_mut().enumerate() {
            let corrected = match (older, rk) {
                (Some(older), Some(rk)) => {
                    let d1 = (older[i] - m0[i]) / rk;
                    rhos[0] * d1 + rhos[1] * (prediction[i] - m0[i])
                }
                _ => rhos[1] * (prediction[i] - m0[i]),
            };
            *x = ratio * last[i] - base * m0[i] - residual * corrected;
        }
    }
}

/// The log of the signal-to-noise ratio at noise level `sigma`.
fn lambda(sigma: f32) -> f32 {
    (1.0 - sigma).ln() - sigma.ln()
}

/// `x` such that `a x = b`, by Gaussian elimination with partial pivoting,
/// as LAPACK solves it.
fn solve(mut a: [[f32; 2]; 2], mut b: [f32; 2]) -> [f32; 2] {
    if a[1][0].abs() > a[0][0].abs() {
        a.swap(0, 1);
        b.swap(0, 1);
    }
    let l = a[1][0] * (1.0 / a[0][0]);
    let u = a[1][1] - l * a[0][1];
    let x1 = (b[1] - l * b[0]) / u;
    let x0 = (b[0] - a[0][1] * x1) / a[0][0];
    [x0, x1]
}
