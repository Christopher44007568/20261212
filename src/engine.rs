//! Order-independent identity reconciliation and attributable-fraction report.

use crate::contract::{Record, Version, MISSING_GROUP};
use crate::json_min::JsonValue;
use crate::stats::{Interval, Table};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default)]
struct FnvHasher(u64);

impl Hasher for FnvHasher {
    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(0x100_0000_01b3);
        }
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FnvHasher>>;

const MISSING_GROUP_ID: u32 = u32::MAX;

#[derive(Debug, Clone, Default)]
struct Person {
    group_state: Option<(u32, Version)>,
    exposure_state: Option<(bool, Version)>,
    category_state: Option<(String, Version)>,
    event_state: Option<(bool, Version)>,
    record_count: u64,
    stale_updates: u64,
    conflicts: u64,
}

#[derive(Debug, Default)]
pub struct Auditor {
    persons: FastMap<String, Person>,
    group_ids: FastMap<String, u32>,
    group_labels: Vec<String>,
    pub input_records: u64,
    pub identity_checks: u64,
    pub group_version_checks: u64,
    pub exposure_version_checks: u64,
    pub event_version_checks: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DimensionOutcome {
    Applied,
    Replayed,
    Stale,
    Conflict,
}

impl Auditor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn unique_persons(&self) -> usize {
        self.persons.len()
    }

    fn intern_group(&mut self, group: &str) -> u32 {
        if let Some(id) = self.group_ids.get(group) {
            return *id;
        }
        let id = self.group_labels.len() as u32;
        self.group_labels.push(group.to_owned());
        self.group_ids.insert(group.to_owned(), id);
        id
    }

    pub fn add_record(&mut self, record: Record) {
        self.input_records += 1;
        self.identity_checks += 1;
        if record.group.is_some() || record.group_version.is_known() {
            self.group_version_checks += 1;
        }
        if record.exposed.is_some()
            || record.exposure_category.is_some()
            || record.exposure_version.is_known()
        {
            self.exposure_version_checks += 1;
        }
        if record.event.is_some() || record.event_version.is_known() {
            self.event_version_checks += 1;
        }

        let group_id = record.group.as_ref().map(|group| self.intern_group(group));

        let person = self.persons.entry(record.identity).or_default();
        person.record_count += 1;

        if let Some(group_id) = group_id {
            match apply_dimension(&mut person.group_state, group_id, record.group_version) {
                DimensionOutcome::Applied => {}
                DimensionOutcome::Replayed => {}
                DimensionOutcome::Stale => person.stale_updates += 1,
                DimensionOutcome::Conflict => person.conflicts += 1,
            }
        }

        if let Some(exposed) = record.exposed {
            match apply_dimension(
                &mut person.exposure_state,
                exposed,
                record.exposure_version.clone(),
            ) {
                DimensionOutcome::Applied => {}
                DimensionOutcome::Replayed => {}
                DimensionOutcome::Stale => person.stale_updates += 1,
                DimensionOutcome::Conflict => person.conflicts += 1,
            }
        }

        if let Some(category) = record.exposure_category {
            match apply_dimension(
                &mut person.category_state,
                category,
                record.exposure_version,
            ) {
                DimensionOutcome::Applied => {}
                DimensionOutcome::Replayed => {}
                DimensionOutcome::Stale => person.stale_updates += 1,
                DimensionOutcome::Conflict => person.conflicts += 1,
            }
        }

        if let Some(event) = record.event {
            match apply_dimension(&mut person.event_state, event, record.event_version) {
                DimensionOutcome::Applied => {}
                DimensionOutcome::Replayed => {}
                DimensionOutcome::Stale => person.stale_updates += 1,
                DimensionOutcome::Conflict => person.conflicts += 1,
            }
        }
    }

    pub fn report_json(&self, confidence: f64) -> JsonValue {
        let mut groups: BTreeMap<u32, GroupAccumulator> = BTreeMap::new();
        let mut categories: BTreeMap<String, CategoryAccumulator> = BTreeMap::new();
        let mut conflicting_ids = Vec::new();
        let mut stale_ids = Vec::new();
        let mut unresolved_exposure_ids = Vec::new();
        let mut unresolved_event_ids = Vec::new();

        for (identity, person) in &self.persons {
            let (group_key, group_label, missing_group) = match &person.group_state {
                Some((group_id, _)) => (
                    *group_id,
                    self.group_labels[*group_id as usize].clone(),
                    false,
                ),
                None => (MISSING_GROUP_ID, MISSING_GROUP.to_owned(), true),
            };

            let group = groups
                .entry(group_key)
                .or_insert_with(|| GroupAccumulator::new(group_label, missing_group));
            group.identity_count += 1;
            if person.record_count > 1 {
                group.duplicate_ids.push(identity.clone());
            }
            if person.conflicts > 0 {
                group.conflict_ids.push(identity.clone());
                conflicting_ids.push(identity.clone());
            }
            if person.stale_updates > 0 {
                group.stale_ids.push(identity.clone());
                stale_ids.push(identity.clone());
            }

            if person.exposure_state.is_none() {
                unresolved_exposure_ids.push(identity.clone());
            }
            if person.event_state.is_none() {
                unresolved_event_ids.push(identity.clone());
            }

            if let Some((category, _)) = &person.category_state {
                let category_acc = categories.entry(category.clone()).or_default();
                category_acc.person_count += 1;
                if let Some((exposed, _)) = &person.exposure_state {
                    if *exposed {
                        category_acc.exposed_count += 1;
                    } else {
                        category_acc.unexposed_count += 1;
                    }
                }
                if let Some((event, _)) = &person.event_state {
                    category_acc.event_known_count += 1;
                    if *event {
                        category_acc.event_count += 1;
                    }
                }
            }

            if let (Some((exposed, _)), Some((event, _))) =
                (&person.exposure_state, &person.event_state)
            {
                if *exposed {
                    group.exposed_population += 1;
                    if *event {
                        group.exposed_events += 1;
                    }
                } else {
                    group.unexposed_population += 1;
                    if *event {
                        group.unexposed_events += 1;
                    }
                }
            }
        }

        let mut group_values = Vec::new();
        let mut group_list: Vec<&GroupAccumulator> = groups.values().collect();
        group_list.sort_by(|left, right| {
            left.missing_group
                .cmp(&right.missing_group)
                .then_with(|| left.group_label.cmp(&right.group_label))
        });

        let mut total_exposed_events = 0_u64;
        let mut total_unexposed_events = 0_u64;
        let mut total_exposed_population = 0_u64;
        let mut total_unexposed_population = 0_u64;

        for group in &group_list {
            total_exposed_events += group.exposed_events;
            total_unexposed_events += group.unexposed_events;
            total_exposed_population += group.exposed_population;
            total_unexposed_population += group.unexposed_population;

            let table = Table::compute(
                group.exposed_events,
                group.unexposed_events,
                group.exposed_population,
                group.unexposed_population,
                confidence,
            );
            let group_id_json = if group.missing_group {
                JsonValue::Null
            } else {
                JsonValue::String(group.group_label.clone())
            };
            group_values.push(JsonValue::Object(vec![
                ("group_id".into(), group_id_json),
                (
                    "group_label".into(),
                    JsonValue::String(group.group_label.clone()),
                ),
                ("missing_group".into(), JsonValue::Bool(group.missing_group)),
                (
                    "identity_count".into(),
                    JsonValue::Number(group.identity_count as f64),
                ),
                (
                    "duplicate_identity_count".into(),
                    JsonValue::Number(group.duplicate_ids.len() as f64),
                ),
                (
                    "conflicting_identity_count".into(),
                    JsonValue::Number(group.conflict_ids.len() as f64),
                ),
                (
                    "stale_identity_count".into(),
                    JsonValue::Number(group.stale_ids.len() as f64),
                ),
                ("table".into(), table_json(&table)),
                (
                    "duplicate_identities".into(),
                    string_array(&group.duplicate_ids),
                ),
                (
                    "conflicting_identities".into(),
                    string_array(&group.conflict_ids),
                ),
                ("stale_identities".into(), string_array(&group.stale_ids)),
            ]));
        }

        let overall = Table::compute(
            total_exposed_events,
            total_unexposed_events,
            total_exposed_population,
            total_unexposed_population,
            confidence,
        );

        let mut duplicate_persons: Vec<(&String, &Person)> = self
            .persons
            .iter()
            .filter(|(_, person)| person.record_count > 1)
            .collect();
        duplicate_persons.sort_by(|left, right| left.0.cmp(right.0));
        let duplicate_identities = duplicate_persons
            .iter()
            .map(|(identity, person)| {
                let group_id = match &person.group_state {
                    Some((group_id, _)) => {
                        JsonValue::String(self.group_labels[*group_id as usize].clone())
                    }
                    None => JsonValue::Null,
                };
                let status = if person.conflicts > 0 {
                    "version_conflict"
                } else if person.stale_updates > 0 {
                    "stale_version_update"
                } else {
                    "repeated_identity"
                };
                JsonValue::Object(vec![
                    ("person_id".into(), JsonValue::String(identity.to_string())),
                    ("status".into(), JsonValue::String(status.into())),
                    (
                        "record_count".into(),
                        JsonValue::Number(person.record_count as f64),
                    ),
                    (
                        "extra_record_count".into(),
                        JsonValue::Number((person.record_count - 1) as f64),
                    ),
                    (
                        "stale_update_count".into(),
                        JsonValue::Number(person.stale_updates as f64),
                    ),
                    (
                        "conflict_count".into(),
                        JsonValue::Number(person.conflicts as f64),
                    ),
                    ("group_id".into(), group_id),
                    (
                        "exposure_category".into(),
                        optional_string(person.category_state.as_ref().map(|(value, _)| value)),
                    ),
                    (
                        "exposed".into(),
                        optional_bool(person.exposure_state.as_ref().map(|(value, _)| *value)),
                    ),
                    (
                        "event".into(),
                        optional_bool(person.event_state.as_ref().map(|(value, _)| *value)),
                    ),
                ])
            })
            .collect();

        conflicting_ids.sort();
        conflicting_ids.dedup();
        stale_ids.sort();
        stale_ids.dedup();
        unresolved_exposure_ids.sort();
        unresolved_event_ids.sort();

        let category_values = categories
            .into_iter()
            .map(|(category, acc)| {
                JsonValue::Object(vec![
                    ("exposure_category".into(), JsonValue::String(category)),
                    (
                        "person_count".into(),
                        JsonValue::Number(acc.person_count as f64),
                    ),
                    (
                        "classified_exposed_count".into(),
                        JsonValue::Number(acc.exposed_count as f64),
                    ),
                    (
                        "classified_unexposed_count".into(),
                        JsonValue::Number(acc.unexposed_count as f64),
                    ),
                    (
                        "event_known_count".into(),
                        JsonValue::Number(acc.event_known_count as f64),
                    ),
                    (
                        "event_count".into(),
                        JsonValue::Number(acc.event_count as f64),
                    ),
                ])
            })
            .collect();

        let stale_total: u64 = self
            .persons
            .values()
            .map(|person| person.stale_updates)
            .sum();
        let conflict_total: u64 = self.persons.values().map(|person| person.conflicts).sum();
        let multi_record_extra_observations: u64 = self
            .persons
            .values()
            .filter(|person| person.record_count > 1)
            .map(|person| person.record_count - 1)
            .sum();

        JsonValue::Object(vec![
            (
                "schema".into(),
                JsonValue::String("attributable-fraction-audit/1".into()),
            ),
            (
                "status".into(),
                JsonValue::String(overall.status.to_owned()),
            ),
            ("confidence".into(), JsonValue::Number(confidence)),
            (
                "exposed_event_count".into(),
                JsonValue::Number(overall.exposed_events as f64),
            ),
            (
                "unexposed_event_count".into(),
                JsonValue::Number(overall.unexposed_events as f64),
            ),
            (
                "exposed_population".into(),
                JsonValue::Number(overall.exposed_population as f64),
            ),
            (
                "unexposed_population".into(),
                JsonValue::Number(overall.unexposed_population as f64),
            ),
            (
                "valid_population".into(),
                JsonValue::Number(overall.valid_population as f64),
            ),
            (
                "attributable_fraction".into(),
                optional_number(overall.attributable_fraction),
            ),
            (
                "population_attributable_fraction".into(),
                optional_number(overall.population_attributable_fraction),
            ),
            ("interval".into(), interval_json(overall.interval.as_ref())),
            (
                "counts".into(),
                JsonValue::Object(vec![
                    (
                        "input_records".into(),
                        JsonValue::Number(self.input_records as f64),
                    ),
                    (
                        "unique_persons".into(),
                        JsonValue::Number(self.persons.len() as f64),
                    ),
                    (
                        "valid_persons".into(),
                        JsonValue::Number(overall.valid_population as f64),
                    ),
                    (
                        "unresolved_exposure_identities".into(),
                        JsonValue::Number(unresolved_exposure_ids.len() as f64),
                    ),
                    (
                        "unresolved_event_identities".into(),
                        JsonValue::Number(unresolved_event_ids.len() as f64),
                    ),
                    (
                        "duplicate_identity_count".into(),
                        JsonValue::Number(duplicate_persons.len() as f64),
                    ),
                    (
                        "duplicate_record_count".into(),
                        JsonValue::Number(multi_record_extra_observations as f64),
                    ),
                    (
                        "multi_record_extra_observations".into(),
                        JsonValue::Number(multi_record_extra_observations as f64),
                    ),
                    ("group_count".into(), JsonValue::Number(groups.len() as f64)),
                    (
                        "missing_group_count".into(),
                        JsonValue::Number(
                            group_list
                                .iter()
                                .filter(|group| group.missing_group)
                                .count() as f64,
                        ),
                    ),
                ]),
            ),
            (
                "verification".into(),
                JsonValue::Object(vec![
                    (
                        "identity_checks".into(),
                        JsonValue::Number(self.identity_checks as f64),
                    ),
                    (
                        "group_version_checks".into(),
                        JsonValue::Number(self.group_version_checks as f64),
                    ),
                    (
                        "exposure_version_checks".into(),
                        JsonValue::Number(self.exposure_version_checks as f64),
                    ),
                    (
                        "event_version_checks".into(),
                        JsonValue::Number(self.event_version_checks as f64),
                    ),
                    (
                        "stale_version_updates".into(),
                        JsonValue::Number(stale_total as f64),
                    ),
                    (
                        "same_version_conflicts".into(),
                        JsonValue::Number(conflict_total as f64),
                    ),
                    (
                        "version_verification_included".into(),
                        JsonValue::Bool(true),
                    ),
                ]),
            ),
            ("overall".into(), table_json(&overall)),
            ("groups".into(), JsonValue::Array(group_values)),
            (
                "exposure_categories".into(),
                JsonValue::Array(category_values),
            ),
            (
                "duplicate_identities".into(),
                JsonValue::Array(duplicate_identities),
            ),
            (
                "anomalies".into(),
                JsonValue::Object(vec![
                    (
                        "conflicting_identities".into(),
                        string_array(&conflicting_ids),
                    ),
                    ("stale_version_identities".into(), string_array(&stale_ids)),
                    (
                        "unresolved_exposure_identities".into(),
                        string_array(&unresolved_exposure_ids),
                    ),
                    (
                        "unresolved_event_identities".into(),
                        string_array(&unresolved_event_ids),
                    ),
                ]),
            ),
        ])
    }
}

#[derive(Debug, Default)]
struct GroupAccumulator {
    group_label: String,
    missing_group: bool,
    identity_count: u64,
    exposed_events: u64,
    unexposed_events: u64,
    exposed_population: u64,
    unexposed_population: u64,
    duplicate_ids: Vec<String>,
    conflict_ids: Vec<String>,
    stale_ids: Vec<String>,
}

impl GroupAccumulator {
    fn new(group_label: String, missing_group: bool) -> Self {
        Self {
            group_label,
            missing_group,
            ..Self::default()
        }
    }
}

#[derive(Debug, Default)]
struct CategoryAccumulator {
    person_count: u64,
    exposed_count: u64,
    unexposed_count: u64,
    event_known_count: u64,
    event_count: u64,
}

fn apply_dimension<T: PartialEq + Clone>(
    slot: &mut Option<(T, Version)>,
    value: T,
    version: Version,
) -> DimensionOutcome {
    match slot {
        None => {
            *slot = Some((value, version));
            DimensionOutcome::Applied
        }
        Some((current_value, current_version)) => match version.partial_cmp(current_version) {
            Some(Ordering::Less) => DimensionOutcome::Stale,
            Some(Ordering::Equal) if current_value == &value => DimensionOutcome::Replayed,
            Some(Ordering::Equal) => DimensionOutcome::Conflict,
            Some(Ordering::Greater) => {
                *slot = Some((value, version));
                DimensionOutcome::Applied
            }
            None => DimensionOutcome::Conflict,
        },
    }
}

fn table_json(table: &Table) -> JsonValue {
    JsonValue::Object(vec![
        ("status".into(), JsonValue::String(table.status.to_owned())),
        (
            "exposed_event_count".into(),
            JsonValue::Number(table.exposed_events as f64),
        ),
        (
            "exposed_non_event_count".into(),
            JsonValue::Number(table.exposed_non_events as f64),
        ),
        (
            "unexposed_event_count".into(),
            JsonValue::Number(table.unexposed_events as f64),
        ),
        (
            "unexposed_non_event_count".into(),
            JsonValue::Number(table.unexposed_non_events as f64),
        ),
        (
            "exposed_population".into(),
            JsonValue::Number(table.exposed_population as f64),
        ),
        (
            "unexposed_population".into(),
            JsonValue::Number(table.unexposed_population as f64),
        ),
        (
            "valid_population".into(),
            JsonValue::Number(table.valid_population as f64),
        ),
        ("exposed_risk".into(), optional_number(table.exposed_risk)),
        (
            "unexposed_risk".into(),
            optional_number(table.unexposed_risk),
        ),
        ("risk_ratio".into(), optional_number(table.risk_ratio)),
        (
            "attributable_fraction".into(),
            optional_number(table.attributable_fraction),
        ),
        (
            "population_attributable_fraction".into(),
            optional_number(table.population_attributable_fraction),
        ),
        ("interval".into(), interval_json(table.interval.as_ref())),
    ])
}

fn interval_json(interval: Option<&Interval>) -> JsonValue {
    let Some(interval) = interval else {
        return JsonValue::Null;
    };
    JsonValue::Object(vec![
        (
            "method".into(),
            JsonValue::String(interval.method.to_owned()),
        ),
        ("confidence".into(), JsonValue::Number(interval.confidence)),
        (
            "status".into(),
            JsonValue::String(interval.status.to_owned()),
        ),
        ("point".into(), optional_number(interval.point)),
        ("lower".into(), optional_number(interval.lower)),
        ("upper".into(), optional_number(interval.upper)),
        ("risk_ratio".into(), optional_number(interval.risk_ratio)),
        (
            "log_risk_ratio".into(),
            optional_number(interval.log_risk_ratio),
        ),
        (
            "standard_error".into(),
            optional_number(interval.standard_error),
        ),
        (
            "risk_ratio_lower".into(),
            optional_number(interval.risk_ratio_lower),
        ),
        (
            "risk_ratio_upper".into(),
            optional_number(interval.risk_ratio_upper),
        ),
        (
            "population_point".into(),
            optional_number(interval.population_point),
        ),
        (
            "population_lower".into(),
            optional_number(interval.population_lower),
        ),
        (
            "population_upper".into(),
            optional_number(interval.population_upper),
        ),
    ])
}

fn optional_number(value: Option<f64>) -> JsonValue {
    match value {
        Some(value) if value.is_finite() => JsonValue::Number(value),
        _ => JsonValue::Null,
    }
}

fn optional_bool(value: Option<bool>) -> JsonValue {
    match value {
        Some(value) => JsonValue::Bool(value),
        None => JsonValue::Null,
    }
}

fn optional_string(value: Option<&String>) -> JsonValue {
    match value {
        Some(value) => JsonValue::String(value.clone()),
        None => JsonValue::Null,
    }
}

fn string_array(values: &[String]) -> JsonValue {
    JsonValue::Array(
        values
            .iter()
            .map(|value| JsonValue::String(value.clone()))
            .collect(),
    )
}
