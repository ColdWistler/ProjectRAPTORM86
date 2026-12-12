pub const ONTOLOGY_VERSION: &str = "uav.ontology.v1";

use crate::contracts::{AVIONICS_FEATURE_NAMES, MISSION_FEATURE_NAMES};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Contract {
    Avionics,
    Mission,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coverage {
    Complete,
    Partial { present: usize, total: usize },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChannelValue {
    pub name: String,
    pub value: f32,
}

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
pub struct Ontology {
    pub version: String,
    pub content_hash: u64,
    nodes: Vec<InternalNode>,
}

#[derive(Debug, Clone)]
struct InternalNode {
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

            let label = node
                .get("label")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .ok_or("node missing `label`")?;

            // Collect parent string
            let parent_str = node
                .get("parent")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            parent_strings.push(parent_str);

            // Parse channels
            let channels = node
                .get("channels")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();

            // Parse rules
            let rules = node
                .get("rules")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();

            // Parse description
            let description = node
                .get("description")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());

            // Parse contract
            let contract = node
                .get("contract")
                .and_then(|v| v.as_str())
                .map(|s| match s {
                    "avionics" => Ok(Contract::Avionics),
                    "mission" => Ok(Contract::Mission),
                    other => Err(format!("unknown contract `{other}`")),
                })
                .unwrap_or_else(|| Ok(Contract::Avionics));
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
        let root_count = internal_nodes
            .iter()
            .zip(&parent_strings)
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
        let mut children_map: std::collections::HashMap<usize, Vec<usize>> =
            std::collections::HashMap::new();
        for (i, node) in internal_nodes.iter_mut().enumerate() {
            if let Some(parent_idx) = node.parent {
                children_map.entry(parent_idx).or_default().push(i);
            }
        }
        for (i, node) in internal_nodes.iter_mut().enumerate() {
            node.children = children_map.get(&i).cloned().unwrap_or_default();
        }

        // Step 5: Cycle detection via parent links
        let root_idx = internal_nodes
            .iter()
            .position(|n| n.parent.is_none())
            .unwrap();
        for (i, _) in internal_nodes.iter().enumerate() {
            let mut visited = std::collections::HashSet::new();
            let mut current = i;
            let mut found_root = false;
            for _ in 0..internal_nodes.len() {
                if visited.contains(&current) {
                    return Err(format!(
                        "ontology has a cycle through node `{}`",
                        internal_nodes[current].id
                    ));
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
                return Err(format!(
                    "ontology has a cycle through node `{}`",
                    internal_nodes[current].id
                ));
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
                        node.id,
                        node.contract.as_str(),
                        internal_nodes[parent_idx].id,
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
        let mut channel_owners: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        for (i, node) in internal_nodes.iter().enumerate() {
            for ch in &node.channels {
                if let Some(&owner) = channel_owners.get(ch) {
                    return Err(format!(
                        "channel `{ch}` appears in both `{}` and `{}`",
                        internal_nodes[owner].id, node.id
                    ));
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
                    return Err(format!(
                        "mission channel `{}` in node {} with {} contract",
                        ch,
                        node.id,
                        effective_contracts[i].as_str()
                    ));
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
        let source =
            std::fs::read_to_string(path).map_err(|e| format!("failed to read ontology: {e}"))?;
        Self::parse_str(&source)
    }

    pub fn version(&self) -> &str {
        &self.version
    }

    pub fn content_hash(&self) -> u64 {
        self.content_hash
    }

    /// Bind this ontology to one run's feature set.
    ///
    /// The active contracts are derived from the exact feature set (19
    /// avionics names, or 19 + 16 mission names); any other set is an error.
    /// Subtrees whose effective contract is inactive are dropped whole, and
    /// the remaining leaf channels must cover the feature set exactly.
    pub fn bind(&self, feature_names: &[String]) -> Result<BoundOntology, String> {
        use std::collections::{BTreeSet, HashSet};

        let avionics: BTreeSet<&str> = AVIONICS_FEATURE_NAMES.iter().copied().collect();
        let all: BTreeSet<&str> = avionics
            .iter()
            .copied()
            .chain(MISSION_FEATURE_NAMES.iter().copied())
            .collect();
        let names: BTreeSet<&str> = feature_names.iter().map(String::as_str).collect();

        let active_contracts: BTreeSet<Contract> = if feature_names.len() == 19 && names == avionics
        {
            BTreeSet::from([Contract::Avionics])
        } else if feature_names.len() == 35 && names == all {
            BTreeSet::from([Contract::Avionics, Contract::Mission])
        } else if feature_names.len() != 19 && feature_names.len() != 35 {
            return Err(format!(
                "feature set has {} channels; expected 19 (avionics) or 35 (mission)",
                feature_names.len()
            ));
        } else {
            let contract = if feature_names.len() == 19 {
                "avionics"
            } else {
                "mission"
            };
            return Err(format!(
                "{}-channel feature set does not match the {contract} contract",
                feature_names.len()
            ));
        };

        // Effective contract per node, identical to the parse-time rule:
        // the root and its direct children use their own contract, deeper
        // nodes inherit their parent's.
        let n = self.nodes.len();
        let root_idx = self
            .nodes
            .iter()
            .position(|node| node.parent.is_none())
            .ok_or("ontology has no root")?;
        let mut effective = vec![Contract::Avionics; n];
        effective[root_idx] = self.nodes[root_idx].contract;
        let mut stack = vec![root_idx];
        while let Some(i) = stack.pop() {
            let eff = effective[i];
            for &c in &self.nodes[i].children {
                effective[c] = if i == root_idx {
                    self.nodes[c].contract
                } else {
                    eff
                };
                stack.push(c);
            }
        }

        // A node is active when its effective contract is active or any
        // descendant is (keeps the active tree connected to the root); an
        // inactive subtree is dropped whole. Post-order over the tree.
        let mut active = vec![false; n];
        let mut post_order = Vec::with_capacity(n);
        let mut stack = vec![(root_idx, false)];
        while let Some((i, processed)) = stack.pop() {
            if processed {
                post_order.push(i);
                continue;
            }
            stack.push((i, true));
            for &c in &self.nodes[i].children {
                stack.push((c, false));
            }
        }
        for &i in &post_order {
            active[i] = active_contracts.contains(&effective[i])
                || self.nodes[i].children.iter().any(|&c| active[c]);
        }

        // Compact the active nodes, preserving declaration order.
        let mut remap: Vec<Option<usize>> = vec![None; n];
        let mut nodes: Vec<BoundNode> = Vec::new();
        for (i, node) in self.nodes.iter().enumerate() {
            if active[i] {
                remap[i] = Some(nodes.len());
                nodes.push(BoundNode {
                    id: node.id.clone(),
                    label: node.label.clone(),
                    description: node.description.clone(),
                    rules: node.rules.clone(),
                    parent: None,
                    children: Vec::new(),
                    channels: node.channels.clone(),
                });
            }
        }
        let root = remap[root_idx].ok_or("ontology root is inactive for this feature set")?;
        for (i, node) in self.nodes.iter().enumerate() {
            if let Some(new_i) = remap[i] {
                nodes[new_i].parent = node.parent.and_then(|p| remap[p]);
                nodes[new_i].children = node.children.iter().filter_map(|&c| remap[c]).collect();
            }
        }

        // Every active leaf channel must be a feature of this run, and every
        // feature must be covered by exactly one active leaf channel.
        let feature_set: HashSet<&str> = feature_names.iter().map(String::as_str).collect();
        let mut channel_leaf = std::collections::BTreeMap::new();
        let mut active_channels = 0usize;
        for (i, node) in nodes.iter().enumerate() {
            if node.channels.is_empty() {
                continue;
            }
            for ch in &node.channels {
                if !feature_set.contains(ch.as_str()) {
                    return Err(format!(
                        "channel `{ch}` in node `{}` is not in this run's features",
                        node.id
                    ));
                }
                channel_leaf.insert(ch.clone(), i);
                active_channels += 1;
            }
        }
        let mut uncovered: Vec<&str> = feature_names
            .iter()
            .filter(|name| !channel_leaf.contains_key(name.as_str()))
            .map(String::as_str)
            .collect();
        if !uncovered.is_empty() {
            uncovered.sort_unstable();
            return Err(format!(
                "feature(s) not covered by ontology: {}",
                uncovered.join(", ")
            ));
        }
        if active_channels != feature_names.len() {
            return Err(format!(
                "ontology covers {active_channels} channels but the run has {} features",
                feature_names.len()
            ));
        }

        Ok(BoundOntology {
            version: self.version.clone(),
            content_hash: self.content_hash,
            nodes,
            root,
            channel_leaf,
            active_channels,
        })
    }
}

/// An [`Ontology`] bound to one run's feature set: the active subtree in
/// declaration order plus the channel→leaf index used by attribution.
/// Owning (no lifetime) so a UI can cache it.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundOntology {
    version: String,
    content_hash: u64,
    nodes: Vec<BoundNode>,
    root: usize,
    channel_leaf: std::collections::BTreeMap<String, usize>,
    active_channels: usize,
}

#[derive(Debug, Clone, PartialEq)]
struct BoundNode {
    id: String,
    label: String,
    description: Option<String>,
    rules: Vec<String>,
    parent: Option<usize>,
    children: Vec<usize>,
    channels: Vec<String>,
}

/// Leaf roll-up: per-channel values plus the node's net/magnitude/present.
struct LeafRollup {
    channels: Vec<ChannelValue>,
    net: f32,
    magnitude: f32,
    present: usize,
}

fn coverage_of(present: usize, total: usize) -> Coverage {
    if present == total {
        Coverage::Complete
    } else {
        Coverage::Partial { present, total }
    }
}

impl BoundOntology {
    pub fn version(&self) -> &str {
        &self.version
    }

    pub fn content_hash(&self) -> u64 {
        self.content_hash
    }

    /// Number of active leaf channels bound to this run.
    pub fn channel_count(&self) -> usize {
        self.active_channels
    }

    /// Active channel names in declaration order.
    pub fn channel_names(&self) -> Vec<&str> {
        let mut names = Vec::with_capacity(self.active_channels);
        for node in &self.nodes {
            names.extend(node.channels.iter().map(String::as_str));
        }
        names
    }

    /// `"Label / ... / channel"` from the root's child down to the channel;
    /// the root label is never included. `None` for an unbound channel.
    pub fn concept_path(&self, channel: &str) -> Option<String> {
        let mut idx = *self.channel_leaf.get(channel)?;
        let mut labels: Vec<&str> = Vec::new();
        while idx != self.root {
            labels.push(self.nodes[idx].label.as_str());
            idx = self.nodes[idx].parent?;
        }
        labels.reverse();
        labels.push(channel);
        Some(labels.join(" / "))
    }

    /// Roll one observation step up the tree. Names absent from
    /// `channel_leaf` land in `unmapped` (sorted map order) and are not
    /// folded into any node.
    pub fn attribute(&self, values: &std::collections::BTreeMap<String, f32>) -> AttributionTree {
        let roll = |node: &BoundNode| -> LeafRollup {
            let mut net = 0.0f32;
            let mut magnitude = 0.0f32;
            let mut present = 0usize;
            let mut channels = Vec::new();
            for ch in &node.channels {
                if let Some(&v) = values.get(ch) {
                    channels.push(ChannelValue {
                        name: ch.clone(),
                        value: v,
                    });
                    net += v;
                    magnitude += v.abs();
                    present += 1;
                }
            }
            LeafRollup {
                channels,
                net,
                magnitude,
                present,
            }
        };
        let (root, _, _) = self.build(self.root, &roll);
        let unmapped = values
            .iter()
            .filter(|(k, _)| !self.channel_leaf.contains_key(*k))
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        let coverage = root.coverage;
        AttributionTree {
            root,
            unmapped,
            coverage,
        }
    }

    /// Roll a series of steps up the tree. Leaf `channels` hold the net per
    /// channel across steps; node magnitude is the sum of absolute per-step
    /// values. Unmapped names are summed across steps, deduplicated by name.
    pub fn attribute_series(
        &self,
        steps: &[std::collections::BTreeMap<String, f32>],
    ) -> AttributionTree {
        let roll = |node: &BoundNode| -> LeafRollup {
            let mut net = 0.0f32;
            let mut magnitude = 0.0f32;
            let mut present = 0usize;
            let mut channels = Vec::new();
            for ch in &node.channels {
                let mut channel_net = 0.0f32;
                let mut channel_magnitude = 0.0f32;
                let mut seen = false;
                for step in steps {
                    if let Some(&v) = step.get(ch) {
                        channel_net += v;
                        channel_magnitude += v.abs();
                        seen = true;
                    }
                }
                if seen {
                    channels.push(ChannelValue {
                        name: ch.clone(),
                        value: channel_net,
                    });
                    net += channel_net;
                    magnitude += channel_magnitude;
                    present += 1;
                }
            }
            LeafRollup {
                channels,
                net,
                magnitude,
                present,
            }
        };
        let (root, _, _) = self.build(self.root, &roll);
        let mut unmapped: std::collections::BTreeMap<String, f32> =
            std::collections::BTreeMap::new();
        for step in steps {
            for (k, v) in step {
                if !self.channel_leaf.contains_key(k) {
                    *unmapped.entry(k.clone()).or_insert(0.0) += v;
                }
            }
        }
        let unmapped: Vec<(String, f32)> = unmapped.into_iter().collect();
        let coverage = root.coverage;
        AttributionTree {
            root,
            unmapped,
            coverage,
        }
    }

    /// Recursive roll-up; returns the node value plus (present, total)
    /// channel coverage aggregated over descendant leaves.
    fn build(
        &self,
        idx: usize,
        roll_leaf: &dyn Fn(&BoundNode) -> LeafRollup,
    ) -> (NodeValue, usize, usize) {
        let node = &self.nodes[idx];
        if !node.channels.is_empty() {
            let r = roll_leaf(node);
            let total = node.channels.len();
            let coverage = coverage_of(r.present, total);
            (
                NodeValue {
                    id: node.id.clone(),
                    label: node.label.clone(),
                    description: node.description.clone(),
                    rules: node.rules.clone(),
                    net: r.net,
                    magnitude: r.magnitude,
                    coverage,
                    children: Vec::new(),
                    channels: r.channels,
                },
                r.present,
                total,
            )
        } else {
            let mut net = 0.0f32;
            let mut magnitude = 0.0f32;
            let mut present = 0usize;
            let mut total = 0usize;
            let mut children = Vec::with_capacity(node.children.len());
            for &c in &node.children {
                let (child, p, t) = self.build(c, roll_leaf);
                net += child.net;
                magnitude += child.magnitude;
                present += p;
                total += t;
                children.push(child);
            }
            let coverage = coverage_of(present, total);
            (
                NodeValue {
                    id: node.id.clone(),
                    label: node.label.clone(),
                    description: node.description.clone(),
                    rules: node.rules.clone(),
                    net,
                    magnitude,
                    coverage,
                    children,
                    channels: Vec::new(),
                },
                present,
                total,
            )
        }
    }
}

/// Rank a node's children by magnitude descending, then id ascending.
pub fn ranked_concepts(node: &NodeValue, n: usize) -> Vec<&NodeValue> {
    let mut ranked: Vec<&NodeValue> = node.children.iter().collect();
    ranked.sort_by(|a, b| {
        b.magnitude
            .total_cmp(&a.magnitude)
            .then_with(|| a.id.cmp(&b.id))
    });
    ranked.truncate(n);
    ranked
}

/// FNV-1a 64-bit hash of `bytes`.
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

impl Coverage {
    pub fn is_complete(self) -> bool {
        matches!(self, Coverage::Complete)
    }
    pub fn label(self) -> String {
        match self {
            Coverage::Complete => "complete".into(),
            Coverage::Partial { present, total } => format!("partial ({present}/{total})"),
        }
    }
}

impl Contract {
    fn as_str(self) -> &'static str {
        match self {
            Contract::Avionics => "avionics",
            Contract::Mission => "mission",
        }
    }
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
        assert!(Ontology::parse_str(dup)
            .unwrap_err()
            .contains("duplicate node id `root`"));

        let missing = r#"version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "a"
label = "A"
parent = "nope""#;
        assert!(Ontology::parse_str(missing)
            .unwrap_err()
            .contains("unknown parent `nope`"));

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
        assert!(Ontology::parse_str(roots)
            .unwrap_err()
            .contains("exactly one root"));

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
        assert!(Ontology::parse_str(mixed)
            .unwrap_err()
            .contains("both channels and children"));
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
        assert!(Ontology::parse_str(dup)
            .unwrap_err()
            .contains("appears in both"));

        let unknown = r#"version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "a"
label = "A"
parent = "root"
channels = ["not_a_channel"]"#;
        assert!(Ontology::parse_str(unknown)
            .unwrap_err()
            .contains("unknown channel `not_a_channel`"));

        let misplaced = r#"version = "v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "a"
label = "A"
parent = "root"
channels = ["pickup_distance"]"#;
        assert!(Ontology::parse_str(misplaced)
            .unwrap_err()
            .contains("mission channel"));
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
        assert!(Ontology::parse_str(src)
            .unwrap_err()
            .contains("conflicts with parent"));
    }

    #[test]
    fn binds_19_and_35_and_drops_the_mission_subtree_for_avionics() {
        let ont = Ontology::embedded().unwrap();
        let av = ont.bind(&crate::contracts::feature_names_for(19)).unwrap();
        assert_eq!(av.channel_count(), 19);
        assert!(av.concept_path("pickup_distance").is_none());

        let mission = ont.bind(&crate::contracts::feature_names_for(35)).unwrap();
        assert_eq!(mission.channel_count(), 35);
        assert_eq!(
            mission.concept_path("pickup_distance").as_deref(),
            Some("Mission / Pickup guidance / pickup_distance")
        );
    }

    #[test]
    fn bind_rejects_an_unknown_width_and_missing_coverage() {
        let ont = Ontology::embedded().unwrap();
        let err = ont
            .bind(&crate::contracts::feature_names_for(7))
            .unwrap_err();
        assert!(err.contains("7 channels"), "{err}");

        let partial = r#"
version = "test.v1"
[[node]]
id = "root"
label = "Root"
[[node]]
id = "only"
label = "Only"
parent = "root"
channels = ["gyro_p"]
"#;
        let err = Ontology::parse_str(partial)
            .unwrap()
            .bind(&crate::contracts::feature_names_for(19))
            .unwrap_err();
        assert!(err.contains("not covered"), "{err}");
        assert!(err.contains("gyro_q"), "{err}");
    }

    #[test]
    fn rolls_up_net_and_magnitude_and_preserves_cancellation() {
        let ont = Ontology::embedded().unwrap();
        let bound = ont.bind(&crate::contracts::feature_names_for(19)).unwrap();
        let mut values = std::collections::BTreeMap::new();
        values.insert("gyro_p".to_string(), 0.5f32);
        values.insert("gyro_q".to_string(), -0.2f32);
        values.insert("sim_time".to_string(), 0.1f32);

        let tree = bound.attribute(&values);
        let vehicle = tree
            .root
            .children
            .iter()
            .find(|n| n.id == "vehicle")
            .unwrap();
        assert!((vehicle.net - 0.3).abs() < 1e-6);
        assert!((vehicle.magnitude - 0.7).abs() < 1e-6);
        assert!((tree.root.net - 0.4).abs() < 1e-6);
        assert!((tree.root.magnitude - 0.8).abs() < 1e-6);

        values.insert("gyro_p".to_string(), 0.2f32);
        values.insert("gyro_q".to_string(), -0.2f32);
        let cancelling = bound.attribute(&values);
        let rates = cancelling
            .root
            .children
            .iter()
            .find(|n| n.id == "vehicle")
            .unwrap()
            .children
            .iter()
            .find(|n| n.id == "vehicle.rates")
            .unwrap();
        assert!(rates.net.abs() < 1e-6);
        assert!((rates.magnitude - 0.4).abs() < 1e-6);
    }

    #[test]
    fn reports_partial_coverage_and_unmapped_names() {
        let bound = Ontology::embedded()
            .unwrap()
            .bind(&crate::contracts::feature_names_for(19))
            .unwrap();
        let mut values = std::collections::BTreeMap::new();
        values.insert("gyro_p".to_string(), 0.5f32);
        values.insert("not_mapped".to_string(), 0.3f32);

        let tree = bound.attribute(&values);
        assert_eq!(
            tree.coverage,
            Coverage::Partial {
                present: 1,
                total: 19
            }
        );
        assert_eq!(tree.unmapped, vec![("not_mapped".to_string(), 0.3)]);
        assert_eq!(tree.root.magnitude, 0.5);
    }

    #[test]
    fn attribute_series_sums_net_and_magnitude_per_step() {
        let bound = Ontology::embedded()
            .unwrap()
            .bind(&crate::contracts::feature_names_for(19))
            .unwrap();
        let step = |v: f32| {
            let mut m = std::collections::BTreeMap::new();
            m.insert("gyro_p".to_string(), v);
            m
        };
        let tree = bound.attribute_series(&[step(1.0), step(-1.0)]);
        assert!(tree.root.net.abs() < 1e-6);
        assert!((tree.root.magnitude - 2.0).abs() < 1e-6);
    }

    #[test]
    fn concept_paths_and_ranking_are_deterministic() {
        let bound = Ontology::embedded()
            .unwrap()
            .bind(&crate::contracts::feature_names_for(19))
            .unwrap();
        assert_eq!(
            bound.concept_path("gyro_q").as_deref(),
            Some("Vehicle state / Attitude & rates / gyro_q")
        );
        let mut values = std::collections::BTreeMap::new();
        values.insert("gyro_p".to_string(), 0.1f32);
        values.insert("sim_time".to_string(), 0.9f32);
        let tree = bound.attribute(&values);
        let ranked = ranked_concepts(&tree.root, 2);
        assert_eq!(ranked[0].id, "context");
        assert_eq!(ranked[1].id, "vehicle");
    }

    #[test]
    fn fnv1a_64_matches_known_vectors() {
        assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a_64(b"a"), 0xaf63_dc4c_8601_ec8c);
    }
}
