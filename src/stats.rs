//! Exact counting layer and Katz log-risk-ratio intervals.

#[derive(Debug, Clone)]
pub struct Interval {
    pub method: &'static str,
    pub confidence: f64,
    pub status: &'static str,
    pub risk_ratio: Option<f64>,
    pub log_risk_ratio: Option<f64>,
    pub standard_error: Option<f64>,
    pub point: Option<f64>,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    pub risk_ratio_lower: Option<f64>,
    pub risk_ratio_upper: Option<f64>,
    pub population_point: Option<f64>,
    pub population_lower: Option<f64>,
    pub population_upper: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct Table {
    pub exposed_events: u64,
    pub exposed_non_events: u64,
    pub unexposed_events: u64,
    pub unexposed_non_events: u64,
    pub exposed_population: u64,
    pub unexposed_population: u64,
    pub valid_population: u64,
    pub exposed_risk: Option<f64>,
    pub unexposed_risk: Option<f64>,
    pub risk_ratio: Option<f64>,
    pub attributable_fraction: Option<f64>,
    pub population_attributable_fraction: Option<f64>,
    pub status: &'static str,
    pub interval: Option<Interval>,
}

impl Table {
    pub fn compute(
        exposed_events: u64,
        unexposed_events: u64,
        exposed_population: u64,
        unexposed_population: u64,
        confidence: f64,
    ) -> Self {
        let exposed_non_events = exposed_population.saturating_sub(exposed_events);
        let unexposed_non_events = unexposed_population.saturating_sub(unexposed_events);
        let valid_population = exposed_population + unexposed_population;

        let exposed_risk = ratio(exposed_events, exposed_population);
        let unexposed_risk = ratio(unexposed_events, unexposed_population);

        let status = if valid_population == 0 {
            "empty"
        } else if exposed_population == 0 {
            "zero_exposed_population"
        } else if unexposed_population == 0 {
            "all_exposed"
        } else if exposed_events == 0 && unexposed_events == 0 {
            "zero_events"
        } else if exposed_events == 0 {
            "zero_exposed_events"
        } else if unexposed_events == 0 {
            "zero_unexposed_events"
        } else {
            "estimable"
        };

        let risk_ratio = match (exposed_risk, unexposed_risk) {
            (Some(exposed_risk), Some(unexposed_risk)) if unexposed_risk > 0.0 => {
                Some(exposed_risk / unexposed_risk)
            }
            _ => None,
        };

        // Attributable fraction among the exposed: 1 - R0/R1.  It is only
        // algebraically defined when the exposed arm has at least one event.
        let attributable_fraction =
            if exposed_events > 0 && exposed_population > 0 && unexposed_population > 0 {
                Some(
                    1.0 - (unexposed_events as f64 * exposed_population as f64)
                        / (exposed_events as f64 * unexposed_population as f64),
                )
            } else {
                None
            };

        // Population attributable fraction from the observed total risk.
        let total_events = exposed_events + unexposed_events;
        let population_attributable_fraction = if total_events > 0 && unexposed_population > 0 {
            Some(
                1.0 - (unexposed_events as f64 * valid_population as f64)
                    / (unexposed_population as f64 * total_events as f64),
            )
        } else {
            None
        };

        let interval = katz_interval(
            exposed_events,
            exposed_population,
            unexposed_events,
            unexposed_population,
            valid_population,
            confidence,
            risk_ratio,
            attributable_fraction,
            population_attributable_fraction,
            status,
        );

        Table {
            exposed_events,
            exposed_non_events,
            unexposed_events,
            unexposed_non_events,
            exposed_population,
            unexposed_population,
            valid_population,
            exposed_risk,
            unexposed_risk,
            risk_ratio,
            attributable_fraction,
            population_attributable_fraction,
            status,
            interval,
        }
    }
}

fn ratio(numerator: u64, denominator: u64) -> Option<f64> {
    if denominator == 0 {
        None
    } else {
        Some(numerator as f64 / denominator as f64)
    }
}

fn z_value(confidence: f64) -> Option<f64> {
    if (confidence - 0.90).abs() < 1.0e-12 {
        Some(1.644_853_626_951_472_2)
    } else if (confidence - 0.95).abs() < 1.0e-12 {
        Some(1.959_963_984_540_019_9)
    } else if (confidence - 0.99).abs() < 1.0e-12 {
        Some(2.575_829_303_548_900_4)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn katz_interval(
    a: u64,
    n1: u64,
    c: u64,
    n0: u64,
    n: u64,
    confidence: f64,
    risk_ratio: Option<f64>,
    point: Option<f64>,
    population_point: Option<f64>,
    status: &'static str,
) -> Option<Interval> {
    let z = z_value(confidence)?;

    // Katz's log-risk-ratio variance contains reciprocal event counts.  A
    // zero event cell therefore has no finite Wald/Katz interval.  The count
    // layer is left at its real zero instead of inserting a continuity
    // correction or a default event.
    if a == 0 || c == 0 || n1 == 0 || n0 == 0 || risk_ratio.is_none() {
        return Some(Interval {
            method: "katz_log_risk_ratio",
            confidence,
            status: "interval_not_estimable",
            risk_ratio,
            log_risk_ratio: None,
            standard_error: None,
            point,
            lower: None,
            upper: None,
            risk_ratio_lower: None,
            risk_ratio_upper: None,
            population_point,
            population_lower: None,
            population_upper: None,
        });
    }

    let rr = risk_ratio?;
    let log_rr = rr.ln();
    let variance = 1.0 / a as f64 - 1.0 / n1 as f64 + 1.0 / c as f64 - 1.0 / n0 as f64;
    if variance < 0.0 && variance > -1.0e-15 {
        // Floating-point cancellation at an all-event arm can produce a tiny
        // negative value; the mathematical variance is nonnegative.
    }
    let standard_error = variance.max(0.0).sqrt();
    let margin = z * standard_error;
    let log_lower = log_rr - margin;
    let log_upper = log_rr + margin;
    let rr_lower = log_lower.exp();
    let rr_upper = log_upper.exp();

    // AF_e = 1 - exp(-log RR), monotone in log RR.
    let lower = 1.0 - (-log_lower).exp();
    let upper = 1.0 - (-log_upper).exp();

    // Transform the same RR interval for the exposure-prevalence PAF while
    // holding the observed exposure fraction fixed.
    let exposure_prevalence = n1 as f64 / n as f64;
    let paf_lower = population_fraction_from_rr(exposure_prevalence, rr_lower);
    let paf_upper = population_fraction_from_rr(exposure_prevalence, rr_upper);

    Some(Interval {
        method: "katz_log_risk_ratio",
        confidence,
        status,
        risk_ratio: Some(rr),
        log_risk_ratio: Some(log_rr),
        standard_error: Some(standard_error),
        point,
        lower: Some(lower),
        upper: Some(upper),
        risk_ratio_lower: Some(rr_lower),
        risk_ratio_upper: Some(rr_upper),
        population_point,
        population_lower: Some(paf_lower),
        population_upper: Some(paf_upper),
    })
}

fn population_fraction_from_rr(exposure_prevalence: f64, rr: f64) -> f64 {
    let denominator = 1.0 + exposure_prevalence * (rr - 1.0);
    if denominator.abs() < 1.0e-15 {
        f64::NAN
    } else {
        exposure_prevalence * (rr - 1.0) / denominator
    }
}

#[cfg(test)]
mod tests {
    use super::Table;

    #[test]
    fn known_table_matches_hand_calculation() {
        let table = Table::compute(80, 10, 100, 100, 0.95);
        assert_eq!(table.status, "estimable");
        assert!((table.attributable_fraction.unwrap() - 0.875).abs() < 1.0e-12);
        let interval = table.interval.unwrap();
        assert!((interval.lower.unwrap() - 0.773).abs() < 0.01);
        assert!((interval.upper.unwrap() - 0.931).abs() < 0.01);
    }

    #[test]
    fn zero_event_cells_keep_real_counts_and_null_interval() {
        let table = Table::compute(0, 0, 100, 100, 0.95);
        assert_eq!(table.status, "zero_events");
        assert_eq!(table.valid_population, 200);
        assert!(table.attributable_fraction.is_none());
        assert!(table.interval.unwrap().lower.is_none());

        let all_exposed = Table::compute(40, 0, 80, 0, 0.95);
        assert_eq!(all_exposed.status, "all_exposed");
        assert_eq!(all_exposed.valid_population, 80);
        assert!(all_exposed.interval.unwrap().upper.is_none());
    }
}
