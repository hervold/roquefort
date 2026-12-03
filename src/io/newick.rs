// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrapper for the rust-bio NEWICK IO module.

use petgraph::Direction;
use bio::bio_types::phylogeny::Tree;
use pyo3::prelude::*;

use super::{parse_path, py_err};

/// A phylogenetic tree parsed from Newick format.
#[pyclass(name = "NewickTree", module = "roquefort")]
pub struct NewickTree {
    inner: Tree,
}

#[pymethods]
impl NewickTree {
    /// Parse a tree from a Newick string. Raises `ValueError` on invalid content.
    #[staticmethod]
    fn from_string(content: &str) -> PyResult<Self> {
        let inner = bio::io::newick::from_string(content).map_err(|e| py_err(e.to_string()))?;
        Ok(NewickTree { inner })
    }

    /// Parse a tree from a Newick file. Raises `ValueError` on invalid content.
    #[staticmethod]
    fn from_file(path: &Bound<'_, PyAny>) -> PyResult<Self> {
        let path = parse_path(path)?;
        let inner = bio::io::newick::from_file(&path).map_err(|e| py_err(e.to_string()))?;
        Ok(NewickTree { inner })
    }

    /// The number of nodes (taxa) in the tree.
    fn num_nodes(&self) -> usize {
        self.inner.g.node_count()
    }

    /// The number of edges in the tree.
    fn num_edges(&self) -> usize {
        self.inner.g.edge_count()
    }

    /// The names of all nodes, in insertion order.
    fn nodes(&self) -> Vec<String> {
        self.inner
            .g
            .node_indices()
            .filter_map(|i| self.inner.g.node_weight(i).cloned())
            .collect()
    }

    /// The names of the leaf nodes (nodes with no outgoing edges), in insertion order.
    fn taxa(&self) -> Vec<String> {
        self.inner
            .g
            .node_indices()
            .filter(|&i| {
                self.inner
                    .g
                    .neighbors_directed(i, Direction::Outgoing)
                    .count()
                    == 0
            })
            .filter_map(|i| self.inner.g.node_weight(i).cloned())
            .collect()
    }

    /// The name of the root node (the node with no incoming edges), or `None`
    /// if the tree has no unique root.
    fn root(&self) -> Option<String> {
        let mut roots = self
            .inner
            .g
            .node_indices()
            .filter(|&i| {
                self.inner
                    .g
                    .neighbors_directed(i, Direction::Incoming)
                    .count()
                    == 0
            });
        match (roots.next(), roots.next()) {
            (Some(root), None) => self.inner.g.node_weight(root).cloned(),
            _ => None,
        }
    }

    /// The edges of the tree as a list of `(parent, child, weight)` tuples.
    /// `weight` is `None` when the edge has no defined weight (NaN).
    fn edges(&self) -> Vec<(String, String, Option<f64>)> {
        let mut out = Vec::new();
        for edge in self.inner.g.edge_indices() {
            if let Some((parent, child)) = self.inner.g.edge_endpoints(edge) {
                let weight = self
                    .inner
                    .g
                    .edge_weight(edge)
                    .copied()
                    .filter(|w| !w.is_nan())
                    .map(|w| w as f64);
                let parent_name = self.inner.g.node_weight(parent).cloned().unwrap_or_default();
                let child_name = self.inner.g.node_weight(child).cloned().unwrap_or_default();
                out.push((parent_name, child_name, weight));
            }
        }
        out
    }

    fn __repr__(&self) -> String {
        format!(
            "NewickTree(nodes={}, edges={})",
            self.inner.g.node_count(),
            self.inner.g.edge_count()
        )
    }
}
