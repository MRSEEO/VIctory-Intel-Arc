//! Room that only a burst needed, given back (`KLBF_SHRINK_KEPT=1`, off by default).
//!
//! A table that is cleared and a buffer that is reused keep the capacity of
//! the biggest burst they ever saw. With `KLBF_SHRINK_KEPT=1`:
//! - at a host list's reset, a cleared table whose capacity is more than 4x
//!   what it held and more than 1024 entries is shrunk to `held`;
//! - a thread-local texture read buffer grows to the exact requested size and
//!   is freed after any use that left its capacity over 8 MiB.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hash};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// A cleared table is shrunk only when its capacity exceeds this many entries.
const TABLE_ROOM: usize = 1024;

/// ...and only when its capacity exceeds this multiple of what it held.
const TABLE_TIMES: usize = 4;

/// A thread-local read buffer with capacity above 8 MiB is freed after use.
const BUFFER_ROOM: usize = 8 << 20;

/// Counters since start: `[tables_shrunk, table_bytes_freed, buffers_freed, buffer_bytes_freed]`.
static GIVEN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// `KLBF_SHRINK_KEPT=1` (off by default).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("KLBF_SHRINK_KEPT").is_ok_and(|v| v.trim() == "1"))
}

fn table_size(room: usize, held: usize) -> Option<usize> {
    (room > TABLE_ROOM && room > held.saturating_mul(TABLE_TIMES)).then_some(held)
}

fn given_back(room: usize) -> bool {
    room > BUFFER_ROOM
}

/// Clears a host list's table at reset. When `KLBF_SHRINK_KEPT=1` is active,
/// shrinks tables that held far fewer entries than their burst capacity.
pub(crate) fn clear_table<K: Eq + Hash, V, S: BuildHasher>(table: &mut HashMap<K, V, S>) {
    let held = table.len();
    table.clear();
    if on() && held > 0 {
        shrink_cleared(table, held);
    }
}

fn shrink_cleared<K: Eq + Hash, V, S: BuildHasher>(
    table: &mut HashMap<K, V, S>,
    held: usize,
) -> Option<u64> {
    let room = table.capacity();
    let size = table_size(room, held)?;
    table.shrink_to(size);
    let bytes = (room.saturating_sub(table.capacity()) * size_of::<(K, V)>()) as u64;
    GIVEN[0].fetch_add(1, Relaxed);
    GIVEN[1].fetch_add(bytes, Relaxed);
    Some(bytes)
}

/// Ensures `buffer` has length at least `size`. With `KLBF_SHRINK_KEPT=1`,
/// reserves exact capacity so <= 8 MiB reads do not double past 8 MiB.
pub(crate) fn grow(buffer: &mut Vec<u8>, size: usize) {
    grow_to(buffer, size, on());
}

fn grow_to(buffer: &mut Vec<u8>, size: usize, exact: bool) {
    if buffer.len() < size {
        if exact {
            buffer.reserve_exact(size - buffer.len());
        }
        buffer.resize(size, 0);
    }
}

/// After using a thread-local read buffer: frees it if `KLBF_SHRINK_KEPT=1`
/// and its capacity exceeds 8 MiB.
pub(crate) fn after_use(buffer: &mut Vec<u8>) {
    if on() {
        give_back(buffer);
    }
}

fn give_back(buffer: &mut Vec<u8>) -> Option<u64> {
    let room = buffer.capacity();
    if !given_back(room) {
        return None;
    }
    *buffer = Vec::new();
    GIVEN[2].fetch_add(1, Relaxed);
    GIVEN[3].fetch_add(room as u64, Relaxed);
    Some(room as u64)
}

/// Housekeeping summary of burst capacity returned since start.
pub(crate) fn text() -> String {
    let given: [u64; 4] = std::array::from_fn(|i| GIVEN[i].load(Relaxed));
    let mb = |bytes: u64| bytes as f64 / f64::from(1u32 << 20);
    format!(
        "room only a burst needed, given back (KLBF_SHRINK_KEPT={}): host list tables made smaller {} \
         (about {:.1} MB), read buffers {} ({:.1} MB)",
        u8::from(on()),
        given[0],
        mb(given[1]),
        given[2],
        mb(given[3])
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_big_table_that_held_a_quarter_or_less_is_made_anew() {
        assert_eq!(table_size(1024, 0), None);
        assert_eq!(table_size(896, 3), None);
        assert_eq!(table_size(1792, 448), None);
        assert_eq!(table_size(1792, 1000), None);
        assert_eq!(table_size(1792, 447), Some(447));
        assert_eq!(table_size(7168, 0), Some(0));
        assert_eq!(table_size(usize::MAX, usize::MAX / 2), None);
    }

    #[test]
    fn a_burst_table_is_made_anew_at_what_it_held_and_a_steady_one_kept() {
        let entry = size_of::<(usize, u64)>() as u64;
        let mut table: HashMap<usize, u64> = HashMap::new();
        table.extend((0..5000).map(|i| (i, 0)));
        let room = table.capacity();
        table.clear();
        assert_eq!(shrink_cleared(&mut table, 5000), None);
        assert_eq!(table.capacity(), room);
        table.extend((0..10).map(|i| (i, 0)));
        assert_eq!(table.capacity(), room);
        table.clear();
        let bytes = shrink_cleared(&mut table, 10).expect("made anew");
        assert!(table.is_empty());
        assert!((10..64).contains(&table.capacity()), "{}", table.capacity());
        assert_eq!(bytes, (room - table.capacity()) as u64 * entry);
        table.extend((0..100).map(|i| (i, i as u64 * 3)));
        assert_eq!(table.get(&99), Some(&297));
        table.extend((0..5000).map(|i| (i, 0)));
        let room = table.capacity();
        table.clear();
        assert_eq!(shrink_cleared(&mut table, 0), Some(room as u64 * entry));
        assert_eq!(table.capacity(), 0);
    }

    #[test]
    fn a_read_buffer_over_8_mib_is_given_back_after_its_use() {
        assert!(!given_back(0));
        assert!(!given_back(8 << 20));
        assert!(given_back((8 << 20) + 1));
        let mut small = vec![7u8; 8 << 20];
        assert_eq!(give_back(&mut small), None);
        assert_eq!(small.len(), 8 << 20);
        let mut big = vec![7u8; 9 << 20];
        let room = big.capacity() as u64;
        assert_eq!(give_back(&mut big), Some(room));
        assert_eq!(big.capacity(), 0);
    }

    #[test]
    fn grown_to_the_size_asked_a_buffer_under_8_mib_stays() {
        let mut buffer = Vec::new();
        for size in [1 << 20, 5 << 20, 7 << 20, 8 << 20, 2 << 20] {
            grow_to(&mut buffer, size, true);
            assert!(buffer.len() >= size);
            assert_eq!(give_back(&mut buffer), None, "{size}");
        }
        grow_to(&mut buffer, 12 << 20, true);
        assert_eq!(buffer.len(), 12 << 20);
        assert!(give_back(&mut buffer).is_some());
        grow_to(&mut buffer, 3 << 20, true);
        assert_eq!(buffer.len(), 3 << 20);
        assert!(!given_back(buffer.capacity()));
    }

    #[test]
    fn the_line_names_the_switch() {
        assert!(text().contains("(KLBF_SHRINK_KEPT="));
    }
}
