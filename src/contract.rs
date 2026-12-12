//! Record normalization, identity keys, binary encodings, and version order.

use crate::json_min::JsonValue;

pub const MISSING_GROUP: &str = "__missing_group__";

#[derive(Debug, Clone)]
pub struct Record {
    pub line: usize,
    pub identity: String,
    pub group: Option<String>,
    pub group_version: Version,
    pub exposed: Option<bool>,
    pub exposure_category: Option<String>,
    pub exposure_version: Version,
    pub event: Option<bool>,
    pub event_version: Version,
}

#[derive(Debug, Clone, PartialEq, PartialOrd)]
pub enum Version {
    Missing,
    Number(f64),
    Text(String),
}

impl Version {
    pub fn from_json(value: Option<&JsonValue>) -> Self {
        let Some(value) = value else {
            return Version::Missing;
        };
        match value {
            JsonValue::Number(number) if number.is_finite() => Version::Number(*number),
            JsonValue::String(text) => {
                let text = text.trim();
                if let Ok(number) = text.parse::<f64>() {
                    if number.is_finite() {
                        Version::Number(number)
                    } else {
                        Version::Text(text.to_owned())
                    }
                } else {
                    Version::Text(text.to_owned())
                }
            }
            JsonValue::Bool(value) => Version::Number(if *value { 1.0 } else { 0.0 }),
            JsonValue::Null => Version::Missing,
            _ => Version::Text(json_value_display(value)),
        }
    }

    pub fn is_known(&self) -> bool {
        !matches!(self, Version::Missing)
    }
}

pub fn parse_record(line: usize, value: JsonValue) -> Result<Record, String> {
    let JsonValue::Object(entries) = value else {
        return Err(format!("line {line}: record must be a JSON object"));
    };

    let mut fields = OwnedFields::default();
    for (key, field_value) in entries {
        let normalized = normalize_key(&key);
        match normalized.as_str() {
            "person_id" | "individual_id" | "individual" | "identity" | "subject_id"
            | "member_id" | "patient_id" | "user_id" | "uid" | "person" | "id" => {
                fields.identity.get_or_insert(field_value);
            }
            "group" | "group_id" | "stratum" | "cohort" | "segment" | "site" | "ward"
            | "organization" | "event_group" | "event_group_id" | "study_group" => {
                fields.group.get_or_insert(field_value);
            }
            "group_version"
            | "group_revision"
            | "group_version_id"
            | "group_updated_at"
            | "group_version_token" => {
                fields.group_version.get_or_insert(field_value);
            }
            "exposed" | "is_exposed" | "has_exposure" | "exposure" | "exposure_status"
            | "treated" | "treatment" | "arm" | "is_treated" | "intervention" => {
                fields.exposed.get_or_insert(field_value);
            }
            "exposure_category" | "exposure_class" | "exposure_level" | "exposure_name"
            | "exposure_group" | "exposure_cohort" | "exposure_label" => {
                fields.exposure_category.get_or_insert(field_value);
            }
            "exposure_version"
            | "exposure_revision"
            | "exposure_updated_at"
            | "exposure_version_id" => {
                fields.exposure_version.get_or_insert(field_value);
            }
            "event" | "has_event" | "event_occurred" | "event_status" | "outcome" | "label"
            | "y" | "case" | "event_indicator" | "occurred" => {
                fields.event.get_or_insert(field_value);
            }
            "event_version" | "outcome_version" | "event_revision" | "event_updated_at"
            | "outcome_updated_at" => {
                fields.event_version.get_or_insert(field_value);
            }
            "version" | "record_version" | "revision" | "updated_at" | "update_time"
            | "sequence" | "seq" => {
                fields.version.get_or_insert(field_value);
            }
            _ => {}
        }
    }

    let identity_value = fields
        .identity
        .as_ref()
        .ok_or_else(|| format!("line {line}: missing identity field (accepted names include person_id, individual_id, id, user_id)"))?;
    let identity = identity_key(identity_value).map_err(|error| format!("line {line}: {error}"))?;

    let record_version = Version::from_json(fields.version.as_ref());
    let group = optional_string(fields.group.as_ref());
    let group_version = version_or(
        fields.group_version.as_ref(),
        &record_version,
        group.is_some(),
    );

    let exposure_category = optional_string(fields.exposure_category.as_ref());
    let explicit_exposed = match fields.exposed.as_ref() {
        Some(value) => Some(normalize_binary(value, "exposure", line)?),
        None => None,
    };
    let exposed =
        explicit_exposed.or_else(|| exposure_category.as_deref().and_then(classify_category));
    let exposure_version = version_or(
        fields.exposure_version.as_ref(),
        &record_version,
        exposed.is_some() || exposure_category.is_some(),
    );

    let event = match fields.event.as_ref() {
        Some(value) => Some(normalize_binary(value, "event", line)?),
        None => None,
    };
    let event_version = version_or(
        fields.event_version.as_ref(),
        &record_version,
        event.is_some(),
    );

    Ok(Record {
        line,
        identity,
        group,
        group_version,
        exposed,
        exposure_category,
        exposure_version,
        event,
        event_version,
    })
}

#[derive(Default)]
struct OwnedFields {
    identity: Option<JsonValue>,
    group: Option<JsonValue>,
    group_version: Option<JsonValue>,
    exposed: Option<JsonValue>,
    exposure_category: Option<JsonValue>,
    exposure_version: Option<JsonValue>,
    event: Option<JsonValue>,
    event_version: Option<JsonValue>,
    version: Option<JsonValue>,
}

fn version_or(value: Option<&JsonValue>, fallback: &Version, has_value: bool) -> Version {
    if !has_value {
        return Version::Missing;
    }
    value
        .map(|value| Version::from_json(Some(value)))
        .filter(Version::is_known)
        .unwrap_or_else(|| fallback.clone())
}

fn normalize_key(key: &str) -> String {
    key.trim()
        .to_lowercase()
        .chars()
        .map(|character| {
            if character == '-' || character == ' ' {
                '_'
            } else {
                character
            }
        })
        .collect()
}

fn identity_key(value: &JsonValue) -> Result<String, String> {
    match value {
        JsonValue::String(text) => {
            let text = text.trim();
            if text.is_empty() {
                Err("identity is empty".into())
            } else {
                Ok(text.to_owned())
            }
        }
        JsonValue::Number(number) if number.is_finite() => {
            if number.fract() == 0.0 && number.abs() < 1.0e18 {
                Ok(format!("{}", *number as i64))
            } else {
                Ok(format!("{number}"))
            }
        }
        JsonValue::Bool(value) => Ok(value.to_string()),
        other => Err(format!("unsupported identity value {other:?}")),
    }
}

fn optional_string(value: Option<&JsonValue>) -> Option<String> {
    let value = value?;
    let text = match value {
        JsonValue::String(text) => text.trim().to_owned(),
        JsonValue::Number(number) if number.is_finite() => {
            if number.fract() == 0.0 && number.abs() < 1.0e18 {
                format!("{}", *number as i64)
            } else {
                format!("{number}")
            }
        }
        JsonValue::Bool(value) => value.to_string(),
        JsonValue::Null => return None,
        other => json_value_display(other),
    };
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

fn json_value_display(value: &JsonValue) -> String {
    match value {
        JsonValue::String(text) => text.clone(),
        JsonValue::Number(number) => format!("{number}"),
        JsonValue::Bool(value) => value.to_string(),
        JsonValue::Null => String::new(),
        JsonValue::Array(_) | JsonValue::Object(_) => "[complex-value]".into(),
    }
}

pub fn normalize_binary(value: &JsonValue, field: &str, line: usize) -> Result<bool, String> {
    match value {
        JsonValue::Bool(value) => Ok(*value),
        JsonValue::Number(number) if *number == 0.0 => Ok(false),
        JsonValue::Number(number) if *number == 1.0 => Ok(true),
        JsonValue::String(text) => {
            let token = normalize_key(text);
            if TRUE_TOKENS.contains(&token.as_str()) {
                Ok(true)
            } else if FALSE_TOKENS.contains(&token.as_str()) {
                Ok(false)
            } else {
                text.trim()
                    .parse::<f64>()
                    .map_err(|_| format!("line {line}: invalid binary {field} value {text:?}"))
                    .and_then(|number| {
                        if number == 0.0 {
                            Ok(false)
                        } else if number == 1.0 {
                            Ok(true)
                        } else {
                            Err(format!(
                                "line {line}: binary {field} must be 0 or 1, got {text:?}"
                            ))
                        }
                    })
            }
        }
        JsonValue::Null => Err(format!("line {line}: binary {field} is null")),
        other => Err(format!(
            "line {line}: unsupported binary {field} value {other:?}"
        )),
    }
}

fn classify_category(category: &str) -> Option<bool> {
    let token = normalize_key(category);
    if TRUE_CATEGORY_TOKENS.contains(&token.as_str()) {
        Some(true)
    } else if FALSE_CATEGORY_TOKENS.contains(&token.as_str()) {
        Some(false)
    } else {
        None
    }
}

const TRUE_TOKENS: &[&str] = &[
    "1",
    "true",
    "t",
    "yes",
    "y",
    "positive",
    "pos",
    "event",
    "events",
    "occurred",
    "success",
    "succeeded",
    "present",
    "case",
];

const FALSE_TOKENS: &[&str] = &[
    "0",
    "false",
    "f",
    "no",
    "n",
    "negative",
    "neg",
    "absent",
    "none",
    "no_event",
    "not_occurred",
    "control",
];

const TRUE_CATEGORY_TOKENS: &[&str] = &[
    "exposed",
    "exposure",
    "treated",
    "treatment",
    "intervention",
    "active",
    "high",
    "high_exposure",
    "case",
    "cases",
    "yes",
    "1",
];

const FALSE_CATEGORY_TOKENS: &[&str] = &[
    "unexposed",
    "not_exposed",
    "non_exposed",
    "control",
    "reference",
    "ref",
    "baseline",
    "placebo",
    "untreated",
    "low",
    "low_exposure",
    "none",
    "no",
    "0",
];

/// Scalar value accepted by the flat JSONL fast scanner.
#[derive(Debug, Clone)]
pub enum Scalar {
    Null,
    Bool(bool),
    Number(f64),
    Text(String),
}

/// Direct field accumulator used by the byte-level JSONL scanner.
#[derive(Debug, Default)]
pub struct FastRecordBuilder {
    identity: Option<Scalar>,
    group: Option<Scalar>,
    group_version: Option<Scalar>,
    exposed: Option<Scalar>,
    exposure_category: Option<Scalar>,
    exposure_version: Option<Scalar>,
    event: Option<Scalar>,
    event_version: Option<Scalar>,
    version: Option<Scalar>,
}

impl FastRecordBuilder {
    pub fn set_raw(&mut self, key: &str, value: Scalar) {
        match normalize_key(key).as_str() {
            "person_id" | "individual_id" | "individual" | "identity" | "subject_id"
            | "member_id" | "patient_id" | "user_id" | "uid" | "person" | "id" => {
                self.identity.get_or_insert(value);
            }
            "group" | "group_id" | "stratum" | "cohort" | "segment" | "site" | "ward"
            | "organization" | "event_group" | "event_group_id" | "study_group" => {
                self.group.get_or_insert(value);
            }
            "group_version"
            | "group_revision"
            | "group_version_id"
            | "group_updated_at"
            | "group_version_token" => {
                self.group_version.get_or_insert(value);
            }
            "exposed" | "is_exposed" | "has_exposure" | "exposure" | "exposure_status"
            | "treated" | "treatment" | "arm" | "is_treated" | "intervention" => {
                self.exposed.get_or_insert(value);
            }
            "exposure_category" | "exposure_class" | "exposure_level" | "exposure_name"
            | "exposure_group" | "exposure_cohort" | "exposure_label" => {
                self.exposure_category.get_or_insert(value);
            }
            "exposure_version"
            | "exposure_revision"
            | "exposure_updated_at"
            | "exposure_version_id" => {
                self.exposure_version.get_or_insert(value);
            }
            "event" | "has_event" | "event_occurred" | "event_status" | "outcome" | "label"
            | "y" | "case" | "event_indicator" | "occurred" => {
                self.event.get_or_insert(value);
            }
            "event_version" | "outcome_version" | "event_revision" | "event_updated_at"
            | "outcome_updated_at" => {
                self.event_version.get_or_insert(value);
            }
            "version" | "record_version" | "revision" | "updated_at" | "update_time"
            | "sequence" | "seq" => {
                self.version.get_or_insert(value);
            }
            _ => {}
        }
    }

    pub fn finish(self, line: usize) -> Result<Record, String> {
        let identity = match self.identity.ok_or_else(|| {
            format!("line {line}: missing identity field (accepted names include person_id, individual_id, id, user_id)")
        })? {
            Scalar::Text(text) => identity_from_text(&text)?,
            Scalar::Number(number) => identity_from_number(number),
            Scalar::Bool(value) => value.to_string(),
            Scalar::Null => return Err(format!("line {line}: identity is null")),
        };

        let record_version = Version::from_scalar(self.version.as_ref());
        let group = scalar_to_string(self.group);
        let group_version = version_or_scalar(
            self.group_version.as_ref(),
            &record_version,
            group.is_some(),
        );

        let exposure_category = scalar_to_string(self.exposure_category);
        let exposed = match self.exposed {
            Some(value) => Some(binary_from_scalar(&value, "exposure", line)?),
            None => None,
        };
        let exposed = exposed.or_else(|| exposure_category.as_deref().and_then(classify_category));
        let exposure_version = version_or_scalar(
            self.exposure_version.as_ref(),
            &record_version,
            exposed.is_some() || exposure_category.is_some(),
        );

        let event = match self.event {
            Some(value) => Some(binary_from_scalar(&value, "event", line)?),
            None => None,
        };
        let event_version = version_or_scalar(
            self.event_version.as_ref(),
            &record_version,
            event.is_some(),
        );

        Ok(Record {
            line,
            identity,
            group,
            group_version,
            exposed,
            exposure_category,
            exposure_version,
            event,
            event_version,
        })
    }
}

fn identity_from_text(text: &str) -> Result<String, String> {
    let text = text.trim();
    if text.is_empty() {
        Err("identity is empty".into())
    } else {
        Ok(text.to_owned())
    }
}

fn identity_from_number(number: f64) -> String {
    if number.is_finite() && number.fract() == 0.0 && number.abs() < 1.0e18 {
        format!("{}", number as i64)
    } else {
        format!("{number}")
    }
}

fn scalar_to_string(value: Option<Scalar>) -> Option<String> {
    match value {
        Some(Scalar::Text(text)) => {
            let text = text.trim();
            if text.is_empty() {
                None
            } else {
                Some(text.to_owned())
            }
        }
        Some(Scalar::Number(number)) => Some(identity_from_number(number)),
        Some(Scalar::Bool(value)) => Some(value.to_string()),
        Some(Scalar::Null) | None => None,
    }
}

fn binary_from_scalar(value: &Scalar, field: &str, line: usize) -> Result<bool, String> {
    match value {
        Scalar::Bool(value) => Ok(*value),
        Scalar::Number(number) if *number == 0.0 => Ok(false),
        Scalar::Number(number) if *number == 1.0 => Ok(true),
        Scalar::Text(text) => {
            let token = normalize_key(text);
            if TRUE_TOKENS.contains(&token.as_str()) {
                Ok(true)
            } else if FALSE_TOKENS.contains(&token.as_str()) {
                Ok(false)
            } else {
                text.trim()
                    .parse::<f64>()
                    .map_err(|_| format!("line {line}: invalid binary {field} value {text:?}"))
                    .and_then(|number| {
                        if number == 0.0 {
                            Ok(false)
                        } else if number == 1.0 {
                            Ok(true)
                        } else {
                            Err(format!(
                                "line {line}: binary {field} must be 0 or 1, got {text:?}"
                            ))
                        }
                    })
            }
        }
        Scalar::Null => Err(format!("line {line}: binary {field} is null")),
        Scalar::Number(_) => Err(format!("line {line}: binary {field} must be 0 or 1")),
    }
}

fn version_or_scalar(value: Option<&Scalar>, fallback: &Version, has_value: bool) -> Version {
    if !has_value {
        return Version::Missing;
    }
    value
        .map(|value| Version::from_scalar(Some(value)))
        .filter(Version::is_known)
        .unwrap_or_else(|| fallback.clone())
}

impl Version {
    fn from_scalar(value: Option<&Scalar>) -> Self {
        let Some(value) = value else {
            return Version::Missing;
        };
        match value {
            Scalar::Null => Version::Missing,
            Scalar::Bool(value) => Version::Number(if *value { 1.0 } else { 0.0 }),
            Scalar::Number(number) if number.is_finite() => Version::Number(*number),
            Scalar::Text(text) => {
                let text = text.trim();
                if let Ok(number) = text.parse::<f64>() {
                    if number.is_finite() {
                        Version::Number(number)
                    } else {
                        Version::Text(text.to_owned())
                    }
                } else {
                    Version::Text(text.to_owned())
                }
            }
            Scalar::Number(_) => Version::Missing,
        }
    }
}
