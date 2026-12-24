//! What `SELECT` prints and how it sorts: the field list and `ORDER BY`.
//!
//! A field or sort key a listing does not have is refused by name. Printed
//! as the default columns, or left unsorted, the answer would look like the
//! one asked for.

use crate::ast::{Field, OrderBy};
use crate::error::LqlError;

use super::format::{also_display, banner};

/// A key `SELECT … FROM EDGES ORDER BY` sorts on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OrderKey {
    Score,
    Layer,
}

impl OrderKey {
    pub(crate) fn parse(order: &OrderBy) -> Result<Self, LqlError> {
        match order.field.to_ascii_lowercase().as_str() {
            "score" | "confidence" | "c_score" => Ok(Self::Score),
            "layer" => Ok(Self::Layer),
            other => Err(LqlError::Execution(format!(
                "unsupported ORDER BY: `{other}` is not a sort key; supported: score (or \
                 confidence, c_score), layer"
            ))),
        }
    }

    /// The server's name for the key, in `/v1/select`'s `order_by`.
    pub(crate) fn wire_name(self) -> &'static str {
        match self {
            Self::Score => "confidence",
            Self::Layer => "layer",
        }
    }
}

/// Whether `fields` is a list of names and not `*`.
pub(crate) fn names_fields(fields: &[Field]) -> bool {
    fields.iter().any(|f| matches!(f, Field::Named(_)))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Column {
    Entity,
    Layer,
    Feature,
    Token,
    Also,
    Relation,
    Score,
}

impl Column {
    fn parse(name: &str) -> Result<Self, LqlError> {
        Ok(match name.to_ascii_lowercase().as_str() {
            "entity" => Self::Entity,
            "layer" => Self::Layer,
            "feature" => Self::Feature,
            "target" | "token" | "top_token" => Self::Token,
            "also" => Self::Also,
            "relation" => Self::Relation,
            "score" | "confidence" | "c_score" => Self::Score,
            other => {
                return Err(LqlError::Execution(format!(
                    "unsupported field: SELECT has no column `{other}`; supported: *, or a list \
                     of layer, feature, target, also, relation, score, entity"
                )))
            }
        })
    }

    fn header(self) -> &'static str {
        match self {
            Self::Entity => "Entity",
            Self::Layer => "Layer",
            Self::Feature => "Feature",
            Self::Token => "Token",
            Self::Also => "Also",
            Self::Relation => "Relation",
            Self::Score => "Score",
        }
    }

    fn width(self) -> usize {
        match self {
            Self::Layer | Self::Feature | Self::Score => 8,
            Self::Relation => 14,
            Self::Entity | Self::Token => 16,
            Self::Also => 28,
        }
    }
}

/// One listed row, as every slot listing (EDGES, NEAREST, FEATURES) has it.
pub(super) struct RowView<'a> {
    pub(super) layer: usize,
    pub(super) feature: usize,
    pub(super) token: &'a str,
    /// The tokens after the top one, comma-separated, without brackets.
    pub(super) also: &'a str,
    pub(super) relation: &'a str,
    pub(super) score: f32,
}

/// The columns a field list names, in its order.
pub(super) struct Projection {
    columns: Vec<Column>,
    /// The entity the statement names. A slot stores a token and no entity,
    /// so this is the only one a row can show.
    entity: Option<String>,
}

impl Projection {
    /// `None` for `*`: the listing's own layout.
    pub(super) fn parse(fields: &[Field], entity: Option<&str>) -> Result<Option<Self>, LqlError> {
        if !names_fields(fields) {
            return Ok(None);
        }
        let columns = fields
            .iter()
            .map(|field| match field {
                Field::Named(name) => Column::parse(name),
                Field::Star => Err(LqlError::Execution(
                    "SELECT takes * or a list of fields, not both".into(),
                )),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Some(Self {
            columns,
            entity: entity.map(str::to_string),
        }))
    }

    pub(super) fn header(&self) -> Vec<String> {
        let line = self.line(|column| column.header().to_string());
        let width: usize = self.columns.iter().map(|c| c.width() + 1).sum();
        let unnamed = self.entity.is_none() && self.columns.contains(&Column::Entity);
        let note = unnamed.then(|| {
            "note: Entity is empty: a slot stores its target token and no entity. Name one with \
             WHERE entity = \"...\"."
                .to_string()
        });
        note.into_iter().chain([line, banner(width - 1)]).collect()
    }

    pub(super) fn row(&self, row: &RowView<'_>) -> String {
        self.line(|column| match column {
            Column::Entity => self.entity.clone().unwrap_or_else(|| "-".into()),
            Column::Layer => format!("L{}", row.layer),
            Column::Feature => format!("F{}", row.feature),
            Column::Token => row.token.to_string(),
            Column::Also => also_display(row.also),
            Column::Relation => row.relation.to_string(),
            Column::Score => format!("{:.4}", row.score),
        })
    }

    fn line(&self, cell: impl Fn(Column) -> String) -> String {
        let cells: Vec<String> = self
            .columns
            .iter()
            .map(|&column| format!("{:<width$}", cell(column), width = column.width()))
            .collect();
        cells.join(" ").trim_end().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(names: &[&str]) -> Vec<Field> {
        names.iter().map(|n| Field::Named(n.to_string())).collect()
    }

    const ROW: RowView<'_> = RowView {
        layer: 3,
        feature: 7,
        token: "Paris",
        also: "French, Europe",
        relation: "capital",
        score: 0.5,
    };

    #[test]
    fn a_field_list_prints_its_columns_in_its_order() {
        let p = Projection::parse(&named(&["target", "layer"]), None)
            .unwrap()
            .unwrap();
        assert_eq!(p.header()[0], format!("{:<16} Layer", "Token"));
        assert_eq!(p.row(&ROW), format!("{:<16} L3", "Paris"));
    }

    #[test]
    fn every_column_is_printed() {
        let names = [
            "entity", "layer", "feature", "token", "also", "relation", "c_score",
        ];
        let p = Projection::parse(&named(&names), Some("France"))
            .unwrap()
            .unwrap();
        let words: Vec<String> = p.row(&ROW).split_whitespace().map(String::from).collect();
        assert_eq!(
            words,
            ["France", "L3", "F7", "Paris", "[French,", "Europe]", "capital", "0.5000"]
        );
        assert_eq!(
            p.header()[0].split_whitespace().collect::<Vec<_>>(),
            ["Entity", "Layer", "Feature", "Token", "Also", "Relation", "Score"]
        );
    }

    #[test]
    fn a_star_is_the_default_layout_and_does_not_mix_with_names() {
        assert!(Projection::parse(&[Field::Star], None).unwrap().is_none());
        assert!(Projection::parse(&[], None).unwrap().is_none());
        let mixed = [Field::Star, Field::Named("layer".into())];
        assert!(Projection::parse(&mixed, None).is_err());
    }

    #[test]
    fn an_unknown_field_is_refused_and_an_unnamed_entity_is_said_to_be_empty() {
        let error = Projection::parse(&named(&["layer", "distance"]), None)
            .err()
            .expect("refused")
            .to_string();
        assert!(error.contains("`distance`"), "{error}");
        let p = Projection::parse(&named(&["entity", "target"]), None)
            .unwrap()
            .unwrap();
        assert!(p.header()[0].contains("stores its target token and no entity"));
        assert_eq!(p.row(&ROW), format!("{:<16} Paris", "-"));
    }

    #[test]
    fn an_unknown_sort_key_is_refused_by_name() {
        let by = |field: &str| {
            OrderKey::parse(&OrderBy {
                field: field.into(),
                descending: false,
            })
        };
        assert_eq!(by("confidence").unwrap(), OrderKey::Score);
        assert_eq!(by("score").unwrap().wire_name(), "confidence");
        assert_eq!(by("Layer").unwrap().wire_name(), "layer");
        let error = by("feature").unwrap_err().to_string();
        assert!(error.contains("ORDER BY: `feature`"), "{error}");
    }
}
