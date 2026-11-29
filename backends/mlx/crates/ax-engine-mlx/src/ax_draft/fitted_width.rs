//! Single-request version of the AX SGLang cost-based chain width controller.
//! Measure each MLX row shape directly: changing verifier width can change
//! both acceptance and the cost of restoring a partially accepted window.

#[derive(Default)]
struct Arm {
    rounds: u32,
    tokens: f64,
    seconds: f64,
}

impl Arm {
    fn observe(&mut self, tokens: usize, seconds: f64) {
        self.rounds += 1;
        let alpha = 1.0 / f64::from(self.rounds.min(8));
        self.tokens += alpha * (tokens as f64 - self.tokens);
        self.seconds += alpha * (seconds - self.seconds);
    }

    fn speed(&self) -> f64 {
        self.tokens / self.seconds
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum WidthRange {
    ZeroFour,
    OneFour,
    TwoFour,
    #[default]
    ThreeSeven,
}

impl WidthRange {
    pub(crate) fn depths(self) -> [usize; 2] {
        match self {
            Self::ZeroFour => [0, 4],
            Self::OneFour => [1, 4],
            Self::TwoFour => [2, 4],
            Self::ThreeSeven => [3, 7],
        }
    }
}

#[derive(Default)]
pub(crate) struct FittedWidth {
    range: WidthRange,
    arms: [Arm; 2],
    current: usize,
    rounds: u32,
}

impl FittedWidth {
    pub(crate) fn new(range: WidthRange) -> Self {
        Self {
            range,
            ..Self::default()
        }
    }

    fn next_arm(&self) -> usize {
        // Two matched startup samples per arm in ABBA order. After startup
        // periodically remeasure the alternative as the response changes.
        match self.rounds {
            0 | 3 => 0,
            1 | 2 => 1,
            n if n % 12 == 0 => 1 - self.current,
            _ => self.current,
        }
    }

    pub(crate) fn depth(&self) -> usize {
        self.range.depths()[self.next_arm()]
    }

    pub(crate) fn observe(&mut self, proposed: usize, emitted: usize, seconds: f64) {
        let arm = self.next_arm();
        // Budget-capped or terminal rounds are not comparable to full windows.
        if proposed != self.range.depths()[arm]
            || !(1..=proposed + 1).contains(&emitted)
            || !seconds.is_finite()
            || seconds <= 0.0
        {
            return;
        }
        self.arms[arm].observe(emitted, seconds);
        self.rounds += 1;
        let other = 1 - self.current;
        if self.arms.iter().all(|a| a.rounds >= 2)
            && self.arms[other].speed() > 1.08 * self.arms[self.current].speed()
        {
            self.current = other;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::FittedWidth;

    #[test]
    fn chooses_emitted_tokens_per_second_and_probes_again() {
        for (wide_seconds, preferred) in [(0.06, 7), (0.15, 3)] {
            let mut controller = FittedWidth::default();
            for expected in [3, 7, 7, 3] {
                assert_eq!(controller.depth(), expected);
                let (tokens, seconds) = if expected == 3 {
                    (3, 0.05)
                } else {
                    (5, wide_seconds)
                };
                controller.observe(expected, tokens, seconds);
            }
            for _ in 4..12 {
                assert_eq!(controller.depth(), preferred);
                controller.observe(
                    preferred,
                    if preferred == 7 { 5 } else { 3 },
                    if preferred == 7 { wide_seconds } else { 0.05 },
                );
            }
            assert_ne!(controller.depth(), preferred);
        }
    }

    #[test]
    fn one_four_compares_real_round_costs_and_ignores_clipped_wide_windows() {
        let mut controller = FittedWidth::new(super::WidthRange::OneFour);
        for expected in [1, 4, 4, 1] {
            assert_eq!(controller.depth(), expected);
            if expected == 4 {
                controller.observe(1, 2, 0.001);
                assert_eq!(controller.depth(), expected);
            }
            controller.observe(expected, 2, if expected == 1 { 0.02 } else { 0.05 });
        }
        assert_eq!(controller.depth(), 1);
    }

    #[test]
    fn two_and_four_compare_wall_time_and_ignore_clipped_wide_rounds() {
        let mut controller = FittedWidth::new(super::WidthRange::TwoFour);
        for depth in [2, 4, 4, 2] {
            assert_eq!(controller.depth(), depth);
            controller.observe(depth - 1, 1, 0.01);
            assert_eq!(controller.depth(), depth);
            controller.observe(depth, if depth == 2 { 2 } else { 3 }, 0.05);
        }
        assert_eq!(controller.depth(), 4);
    }

    #[test]
    fn direct_rounds_compete_on_real_wall_time_without_a_proposal() {
        let mut controller = FittedWidth::new(super::WidthRange::ZeroFour);
        for expected in [0, 4, 4, 0] {
            assert_eq!(controller.depth(), expected);
            if expected == 0 {
                controller.observe(0, 1, 0.025);
            } else {
                controller.observe(4, 2, 0.070);
            }
        }
        for _ in 4..12 {
            assert_eq!(controller.depth(), 0);
            controller.observe(0, 1, 0.025);
        }
        assert_eq!(controller.depth(), 4);
    }

    #[test]
    fn ignores_partial_windows_and_invalid_measurements() {
        let mut controller = FittedWidth::default();
        for (proposed, emitted, seconds) in
            [(2, 2, 0.01), (3, 0, 0.01), (3, 5, 0.01), (3, 2, f64::NAN)]
        {
            controller.observe(proposed, emitted, seconds);
        }
        assert_eq!(controller.rounds, 0);
        assert_eq!(controller.depth(), 3);
    }
}
