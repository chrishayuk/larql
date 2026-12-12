//! The carrier and head capture files (V3-INTERVENE-1/2): what `vindex3
//! observe --capture-out` / `--capture-heads-out` and LQL's `EXPORT CAPTURE`
//! write, and what a declaration's `{file, layer, site|head, position}`
//! reference and LQL's `IMPORT CAPTURE` read: the run id and, per captured
//! address, the vector and its hash.
//!
//! One definition, so a file one front-end writes is a file the other reads.
//! The cache-row file is its sibling, [`super::intervene_rows_file`].

use serde::{Deserialize, Serialize};

use super::intervene::{vector_sha256, CarrierCapture};
use super::intervene_heads::HeadCapture;
use super::observe::SublayerSite;

/// How a capture file spells a carrier site.
pub fn site_name(site: SublayerSite) -> &'static str {
    match site {
        SublayerSite::Attention => "attention",
        SublayerSite::Ffn => "ffn",
    }
}

/// The carrier site a capture file's spelling names.
pub fn site_named(name: &str) -> Option<SublayerSite> {
    [SublayerSite::Attention, SublayerSite::Ffn]
        .into_iter()
        .find(|&site| site_name(site) == name)
}

/// A carrier capture file (`--capture-out`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CarrierCaptureFile {
    pub run_id: String,
    pub captures: Vec<CarrierCaptureEntry>,
}

/// One captured carrier: what left `site` of `layer` at `position`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CarrierCaptureEntry {
    pub layer: usize,
    pub site: String,
    pub position: usize,
    pub sha256: String,
    pub values: Vec<f32>,
}

/// A head capture file (`--capture-heads-out`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeadCaptureFile {
    pub run_id: String,
    pub captures: Vec<HeadCaptureEntry>,
}

/// One captured `ctx_h`: query head `head` of `layer` at `position`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeadCaptureEntry {
    pub layer: usize,
    pub head: usize,
    pub position: usize,
    pub sha256: String,
    pub values: Vec<f32>,
}

impl CarrierCaptureEntry {
    /// Whether the stored values hash to the stored `sha256`.
    pub fn hash_holds(&self) -> bool {
        vector_sha256(&self.values) == self.sha256
    }
}

impl HeadCaptureEntry {
    /// Whether the stored values hash to the stored `sha256`.
    pub fn hash_holds(&self) -> bool {
        vector_sha256(&self.values) == self.sha256
    }
}

impl CarrierCaptureFile {
    /// The file for every address in `addresses`, in order, or the
    /// addresses the run never reached (`layer:site:position`): a capture
    /// declared and not reached is a refusal, never a shorter file.
    pub fn from_capture(
        run_id: &str,
        capture: &CarrierCapture,
        addresses: &[(usize, SublayerSite, usize)],
    ) -> Result<Self, Vec<String>> {
        let mut captures = Vec::with_capacity(addresses.len());
        let mut missing = Vec::new();
        for &(layer, site, position) in addresses {
            match capture.get(layer, site, position) {
                Some(values) => captures.push(CarrierCaptureEntry {
                    layer,
                    site: site_name(site).to_string(),
                    position,
                    sha256: vector_sha256(values),
                    values: values.to_vec(),
                }),
                None => missing.push(format!("{layer}:{}:{position}", site_name(site))),
            }
        }
        if missing.is_empty() {
            Ok(Self {
                run_id: run_id.to_string(),
                captures,
            })
        } else {
            Err(missing)
        }
    }
}

impl HeadCaptureFile {
    /// The file for every `(layer, head, position)` in `addresses`, in
    /// order, or the addresses the run never reached (`layer:head:position`).
    pub fn from_capture(
        run_id: &str,
        capture: &HeadCapture,
        addresses: &[(usize, usize, usize)],
    ) -> Result<Self, Vec<String>> {
        let mut captures = Vec::with_capacity(addresses.len());
        let mut missing = Vec::new();
        for &(layer, head, position) in addresses {
            match capture.get(layer, head, position) {
                Some(values) => captures.push(HeadCaptureEntry {
                    layer,
                    head,
                    position,
                    sha256: vector_sha256(values),
                    values: values.to_vec(),
                }),
                None => missing.push(format!("{layer}:{head}:{position}")),
            }
        }
        if missing.is_empty() {
            Ok(Self {
                run_id: run_id.to_string(),
                captures,
            })
        } else {
            Err(missing)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_site_round_trips_its_spelling_and_an_unknown_one_is_none() {
        for site in [SublayerSite::Attention, SublayerSite::Ffn] {
            assert_eq!(site_named(site_name(site)), Some(site));
        }
        assert_eq!(site_named("residual"), None);
    }

    #[test]
    fn an_address_never_reached_is_named_not_dropped() {
        let carriers = CarrierCapture::at([(0, SublayerSite::Ffn, 2)]);
        let missing =
            CarrierCaptureFile::from_capture("r", &carriers, &[(0, SublayerSite::Ffn, 2)])
                .unwrap_err();
        assert_eq!(missing, vec!["0:ffn:2".to_string()]);
        assert!(CarrierCaptureFile::from_capture("r", &carriers, &[])
            .unwrap()
            .captures
            .is_empty());

        let heads = HeadCapture::at([(1, 3, 4)]);
        let missing = HeadCaptureFile::from_capture("r", &heads, &[(1, 3, 4)]).unwrap_err();
        assert_eq!(missing, vec!["1:3:4".to_string()]);
    }

    #[test]
    fn an_entry_holds_its_hash_until_its_values_change() {
        let values = vec![0.5f32, -1.0];
        let mut carrier = CarrierCaptureEntry {
            layer: 0,
            site: "ffn".into(),
            position: 1,
            sha256: vector_sha256(&values),
            values: values.clone(),
        };
        assert!(carrier.hash_holds());
        carrier.values[0] = 0.25;
        assert!(!carrier.hash_holds());
        let mut head = HeadCaptureEntry {
            layer: 0,
            head: 1,
            position: 1,
            sha256: vector_sha256(&values),
            values,
        };
        assert!(head.hash_holds());
        head.values[1] = 2.0;
        assert!(!head.hash_holds());
    }
}
