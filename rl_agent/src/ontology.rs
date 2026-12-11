pub const ONTOLOGY_VERSION: &str = "uav.ontology.v1";

use crate::contracts::{AVIONICS_FEATURE_NAMES, MISSION_FEATURE_NAMES};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Contract { Avionics, Mission }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coverage {
    Complete,
    Partial { present: usize, total: usize },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChannelValue { pub name: String, pub value: f32 }

#[derive(Debug, Clone, PartialEq)]
pub struct NodeValue {
    pub id: String,
    pub label: String,
    pub description: Option<String>,
    pub rules: Vec<String>,
    pub net: f32,
    pub magnitude: f32,
    pub coverage: Coverage,
    pub children: Vec<NodeValue>,
    pub channels: Vec<ChannelValue>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AttributionTree {
    pub root: NodeValue,
    pub unmapped: Vec<(String, f32)>,
    pub coverage: Coverage,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct Ontology {
    pub version: String,
    pub content_hash: u64,
    nodes: Vec<InternalNode>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct InternalNode { // label/description/rules are consumed by bind/roll-up in Task 0B
    id: String,
    label: String,
    description: Option<String>,
    rules: Vec<String>,
    parent: Option<usize>,
    children: Vec<usize>,
    channels: Vec<String>,
    contract: Contract,
    contract_explicit: bool,
}

impl Ontology {
    pub fn embedded() -> Result<Self, String> {
        let source = include_str!("ontology/uav.toml");
        Self::parse_str(source)
    }

    pub fn parse_str(source: &str) -> Result<Self, String> {
        // === Pass 1: TOML parse and collect node data ===

        // Step 1: TOML parse error
        let toml_val: toml::Value = match toml::from_str(source) {
            Ok(v) => v,
            Err(e) => return Err(format!("ontology parse error: {e}")),
        };

        // Step 2: Non-empty version
        let version_str = match toml_val.get("version") {
            Some(toml::Value::String(s)) if !s.as_str().is_empty() => s.as_str().to_string(),
            Some(_) => return Err("version is empty".into()),
            None => return Err("non-empty version required".into()),
        };

        // Step 3: At least one node; unique ids
        let nodes_array = match toml_val.get("node") {
            Some(toml::Value::Array(arr)) => arr,
            _ => return Err("at least one node required".into()),
        };

        let mut ids = Vec::new();
        let mut internal_nodes = Vec::new();
        let mut parent_strings: Vec<Option<String>> = Vec::new();

        for node_val in nodes_array.iter() {
            let node = match node_val {
                toml::Value::Table(t) => t,
                _ => return Err("node must be a table".into()),
            };

            let id = match node.get("id").and_then(|v| v.as_str()) {
                Some(id) => id.to_string(),
                None => return Err("node missing `id`".into()),
            };

            if ids.contains(&id) {
                return Err(format!("duplicate node id `{id}`"));
            }
            ids.push(id.clone());

            let label = node.get("label").and_then(|v| v.as_str()).map(|s| s.to_string()).ok_or("node missing `label`")?;

            // Collect parent string
            let parent_str = node.get("parent").and_then(|v| v.as_str()).map(|s| s.to_string());
            parent_strings.push(parent_str);

            // Parse channels
            let channels = node.get("channels").and_then(|v| v.as_array()).map(|arr| {
                arr.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect()
            }).unwrap_or_default();

            // Parse rules
            let rules = node.get("rules").and_then(|v| v.as_array()).map(|arr| {
                arr.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect()
            }).unwrap_or_default();

            // Parse description
            let description = node.get("description").and_then(|v| v.as_str()).map(|s| s.to_string());

            // Parse contract
            let contract = node.get("contract").and_then(|v| v.as_str()).map(|s| {
                match s {
                    "avionics" => Ok(Contract::Avionics),
                    "mission" => Ok(Contract::Mission),
                    other => Err(format!("unknown contract `{other}`")),
                }
            }).unwrap_or_else(|| Ok(Contract::Avionics));
            let contract = contract?;

            internal_nodes.push(InternalNode {
                id: id.clone(),
                label,
                description,
                rules,
                parent: None,
                children: Vec::new(),
                channels,
                contract,
                contract_explicit: node.get("contract").is_some(),
            });
        }

        // === Pass 2: Build id map and resolve parents ===

        // Build id -> index map
        let id_to_idx: std::collections::HashMap<String, usize> = internal_nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id.clone(), i))
            .collect();

        // Step 4: Exactly one root; every other parent resolves
        // A root is a node with no parent string
        let root_count = internal_nodes.iter().zip(&parent_strings)
            .filter(|(_, ps)| ps.is_none())
            .count();
        if root_count != 1 {
            return Err("exactly one root required".into());
        }

        // Resolve parent strings to indices
        for (node, ps) in internal_nodes.iter_mut().zip(&parent_strings) {
            if let Some(parent_str) = ps {
                if parent_str.is_empty() {
                    continue;
                }
                if let Some(&parent_idx) = id_to_idx.get(parent_str.as_str()) {
                    node.parent = Some(parent_idx);
                } else {
                    return Err(format!("unknown parent `{parent_str}`"));
                }
            }
        }

        // Build children map from parent links
        let mut children_map: std::collections::HashMap<usize, Vec<usize>> = std::collections::HashMap::new();
        for (i, node) in internal_nodes.iter_mut().enumerate() {
            if let Some(parent_idx) = node.parent {
                children_map.entry(parent_idx).or_default().push(i);
            }
        }
        for (i, node) in internal_nodes.iter_mut().enumerate() {
            node.children = children_map.get(&i).cloned().unwrap_or_default();
        }

        // Step 5: Cycle detection via parent links
        let root_idx = internal_nodes.iter().position(|n| n.parent.is_none()).unwrap();
        for (i, _) in internal_nodes.iter().enumerate() {
            let mut visited = std::collections::HashSet::new();
            let mut current = i;
            let mut found_root = false;
            for _ in 0..internal_nodes.len() {
                if visited.contains(&current) {
                    return Err(format!("ontology has a cycle through node `{}`", internal_nodes[current].id));
                }
                visited.insert(current);
                if let Some(parent_idx) = internal_nodes[current].parent {
                    current = parent_idx;
                } else {
                    if current == root_idx {
                        found_root = true;
                    }
                    break;
                }
            }
            if !found_root {
                return Err(format!("ontology has a cycle through node `{}`", internal_nodes[current].id));
            }
        }

        // Step 9: Effective contract validation
        // Root uses its explicit contract or Avionics
        // A direct child of root may set a different contract
        // A deeper node's explicit contract must equal its parent's effective contract
        let mut effective_contracts: Vec<Contract> = vec![Contract::Avionics; internal_nodes.len()];
        let root_contract = internal_nodes[root_idx].contract;
        effective_contracts[root_idx] = root_contract;

        let is_direct_child_of_root: Vec<bool> = internal_nodes
            .iter()
            .enumerate()
            .map(|(i, _)| i != root_idx && internal_nodes[i].parent == Some(root_idx))
            .collect();

        for (i, node) in internal_nodes.iter().enumerate() {
            if i == root_idx || is_direct_child_of_root[i] {
                effective_contracts[i] = node.contract;
            } else {
                let parent_idx = node.parent.unwrap();
                effective_contracts[i] = effective_contracts[parent_idx];
            }
        }

        // Check for contract conflicts - only for deeper nodes with explicit contracts
        for (i, node) in internal_nodes.iter().enumerate() {
            if i == root_idx {
                continue;
            }
            if is_direct_child_of_root[i] {
                continue;
            }
            // Deeper node with explicit contract: must match parent's effective contract
            if node.contract_explicit {
                let parent_idx = node.parent.unwrap();
                if node.contract != effective_contracts[parent_idx] {
                    return Err(format!(
                        "node {} contract {} conflicts with parent {} contract {}",
                        node.id, node.contract.as_str(), internal_nodes[parent_idx].id,
                        effective_contracts[parent_idx].as_str()
                    ));
                }
            }
        }

        // Step 6: A node with both channels and children -> "has both channels and children"
        //        a non-root with neither -> "has no channels and no children"
        for (i, node) in internal_nodes.iter().enumerate() {
            let has_channels = !node.channels.is_empty();
            let has_children = !internal_nodes[i].children.is_empty();
            let is_root = node.parent.is_none();
            if has_channels && has_children {
                return Err("has both channels and children".into());
            }
            if !has_channels && !has_children && !is_root {
                return Err("has no channels and no children".into());
            }
        }

        // Step 7: A channel may appear in at most one leaf
        let mut channel_owners: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for (i, node) in internal_nodes.iter().enumerate() {
            for ch in &node.channels {
                if let Some(&owner) = channel_owners.get(ch) {
                    return Err(format!("channel `{ch}` appears in both `{}` and `{}`", internal_nodes[owner].id, node.id));
                }
                channel_owners.insert(ch.clone(), i);
            }
        }

        // Step 8: Channel must be one of AVIONICS_FEATURE_NAMES or MISSION_FEATURE_NAMES
        // Mission channels require a mission contract; avionics channels are always valid
        for (i, node) in internal_nodes.iter().enumerate() {
            for ch in &node.channels {
                let is_avionics = AVIONICS_FEATURE_NAMES.iter().any(|&n| n == ch);
                let is_mission = MISSION_FEATURE_NAMES.iter().any(|&n| n == ch);
                if !is_avionics && !is_mission {
                    return Err(format!("unknown channel `{}` in node `{}`", ch, node.id));
                }
                // Mission channels can only appear in nodes with mission effective contract
                if is_mission && effective_contracts[i] != Contract::Mission {
                    return Err(format!("mission channel `{}` in node {} with {} contract", ch, node.id, effective_contracts[i].as_str()));
                }
            }
        }

        // Step 11: content_hash and version stored
        let content_hash = fnv1a_64(source.as_bytes());

        let ont = Ontology {
            version: version_str,
            content_hash,
            nodes: internal_nodes,
        };
        Ok(ont)
    }

    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let source = std::fs::read_to_string(path).map_err(|e| format!("failed to read ontology: {e}"))?;
        Self::parse_str(&source)
    }

    pub fn version(&self) -> &str { &self.version }

    pub fn content_hash(&self) -> u64 { self.content_hash }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

impl Coverage {
    pub fn is_complete(self) -> bool { matches!(self, Coverage::Complete) }
    pub fn label(self) -> String { match self { Coverage::Complete => "complete".into(), Coverage::Partial { present, total } => format!("partial ({present}/{total})") } }
}

impl Contract {
    fn as_str(self) -> &'static str { match self { Contract::Avionics => "avionics", Contract::Mission => "mission" } }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_ontology_covers_every_contract_channel_exactly_once() {
        let ont = Ontology::embedded().unwrap();
        assert_eq!(ont.version(), "uav.ontology.v1");
        let mut channels = Vec::new();
        for n in ont.nodes.iter() {
            channels.extend(n.channels.iter().cloned());
        }
        assert_eq!(channels.len(), 35);
        channels.sort();
        channels.dedup();
        assert_eq!(channels.len(), 35, "every channel appears exactly once");
        for name in crate::contracts::AVIONICS_FEATURE_NAMES
            .iter()
            .chain(crate::contracts::MISSION_FEATURE_NAMES.iter())
        {
            assert!(channels.contains(&name.to_string()), "missing {name}");
        }
    }

    #[test]
    fn rejects_duplicate_ids_missing_parents_and_cycles() {
        let dup = r#"version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "root"
label = "Again""#;
        assert!(Ontology::parse_str(dup).unwrap_err().contains("duplicate node id `root`"));

        let missing = r#"version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "a"
label = "A"
parent = "nope""#;
        assert!(Ontology::parse_str(missing).unwrap_err().contains("unknown parent `nope`"));

        let cycle = r#"version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "a"
label = "A"
parent = "b"
[[node]]
id = "b"
label = "B"
parent = "a""#;
        assert!(Ontology::parse_str(cycle).unwrap_err().contains("cycle"));
    }

    #[test]
    fn rejects_multiple_roots_and_mixed_nodes() {
        let roots = r#"version = "v1"
[[node]]
id = "r1"
label = "R1"
[[node]]
id = "r2"
label = "R2""#;
        assert!(Ontology::parse_str(roots).unwrap_err().contains("exactly one root"));

        let mixed = r#"version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "a"
label = "A"
parent = "root"
channels = ["gyro_p"]
[[node]]
id = "b"
label = "B"
parent = "a""#;
        assert!(Ontology::parse_str(mixed).unwrap_err().contains("both channels and children"));
    }

    #[test]
    fn rejects_duplicate_unknown_and_misplaced_channels() {
        let dup = r#"version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "a"
label = "A"
parent = "root"
channels = ["gyro_p"]
[[node]]
id = "b"
label = "B"
parent = "root"
channels = ["gyro_p"]"#;
        assert!(Ontology::parse_str(dup).unwrap_err().contains("appears in both"));

        let unknown = r#"version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "a"
label = "A"
parent = "root"
channels = ["not_a_channel"]"#;
        assert!(Ontology::parse_str(unknown).unwrap_err().contains("unknown channel `not_a_channel`"));

        let misplaced = r#"version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "a"
label = "A"
parent = "root"
channels = ["pickup_distance"]"#;
        assert!(Ontology::parse_str(misplaced).unwrap_err().contains("mission channel"));
    }

    #[test]
    fn rejects_a_contract_switch_below_the_root() {
        let src = r#"version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "v"
label = "Vehicle"
parent = "root"
[[node]]
id = "m"
label = "Mission"
parent = "v"
contract = "mission""#;
        assert!(Ontology::parse_str(src).unwrap_err().contains("conflicts with parent"));
    }
}