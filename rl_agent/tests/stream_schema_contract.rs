//! Guards the one contract the Rust writer, the Rust reader, and the Godot
//! reader all duplicate: the stream schema string.
//!
//! `rl_dash` mirrors the frame layout (it depends on `rl_agent` only for the
//! observation record layout) and the Godot script cannot depend on Rust at
//! all, so a source-level assertion is the only way to catch a one-sided bump.

#[test]
fn every_reader_lists_the_writer_schema() {
    let writer = rl_agent::stream::STREAM_SCHEMA;
    assert_eq!(writer, "rl_agent.stream.v3");

    for (name, path) in [
        ("rl_dash", "../rl_dash/src/flight/wire.rs"),
        ("godot", "../godot/scripts/rl_frame_reader.gd"),
    ] {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("{name}: cannot read {path}: {e}"));
        assert!(
            text.contains(writer),
            "{name} ({path}) does not list the writer schema {writer}"
        );
        assert!(
            text.contains("rl_agent.stream.v2"),
            "{name} ({path}) must keep accepting v2 runs"
        );
    }
}
