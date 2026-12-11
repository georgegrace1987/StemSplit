# Changelog

## Unreleased

### Added

- Standalone, single-file Windows executable for launching StemSplit without installing Python; release builds exclude the demo folder.
- Light Mode/Dark Mode toggle switch at the top right of the window; the existing theme is Light Mode.
- Borders around each stem sub-section.
- Collapsible Source, Spectrum, Stems, and individual stem sections.

### Changed

- Scale, estimated Chord and Tempo indicators are centered below each graph.
- The main spectrum indicators share one line, and the light/dark mode choice is remembered between launches.
- The Spectrum section now always analyzes the source mix; the Mix/Stem dropdown was removed.
- Collapsed sections and stem cards release their layout space to expanded content, with scrollbars appearing when content exceeds the window.

### Fixed

- Irregular crackling and slow-sounding in-app playback: soundcard's `play()` releases every free buffer frame on each call, so a write split across passes left stale audio in the device buffer. Playback now writes and releases exactly the frames it has.
- Audible crackle from hard-clipping stem mixes that slightly exceed full scale; playback now uses a soft limiter above 0.8.

## 1.0.0 - 2026-12-10

### Added

- Windows desktop interface for recording system-loopback audio and opening common audio formats.
- Live and recorded frequency-spectrum visualization on a fixed log-frequency scale.
- Demucs `htdemucs_6s` separation into vocals, string, keyboard, percussion, and residual stem groups.
- Stem-specific spectrum analysis and playback controls.
- PANNs AudioSet taxonomy estimation for residual and percussion stems.
- Unique, collision-free output folders for exported stems.
- Support for preserving original source sample rates during analysis and input preparation.
- Unit coverage for spectrum analysis, input validation, stem export, taxonomy mapping, and output-folder selection.
