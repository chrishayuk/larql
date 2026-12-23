//! TTL cache for DESCRIBE results.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;
use std::time::{Duration, Instant};

struct CacheEntry {
    value: serde_json::Value,
    inserted_at: Instant,
}

/// Everything a shared DESCRIBE answer depends on: the request, exactly as
/// asked, and how many times a shared model had been edited or unloaded.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DescribeKey {
    edits: u64,
    model_id: String,
    entity: String,
    band: String,
    limit: usize,
    min_score_bits: u32,
    verbose: bool,
}

/// Most DESCRIBE answers kept at once.
const MAX_DESCRIBE_ENTRIES: usize = 10_000;

/// A full cache drops this fraction of its entries at once, so that finding
/// the oldest is not paid on every insert.
const EVICTED_FRACTION: usize = 10;

/// Drop the oldest entries of a cache that is still full.
fn make_room(entries: &mut HashMap<DescribeKey, CacheEntry>, capacity: usize) {
    if entries.len() < capacity {
        return;
    }
    let mut ages: Vec<Instant> = entries.values().map(|e| e.inserted_at).collect();
    let dropped = (capacity / EVICTED_FRACTION).clamp(1, ages.len());
    let (_, &mut newest_dropped, _) = ages.select_nth_unstable(dropped - 1);
    entries.retain(|_, e| e.inserted_at > newest_dropped);
}

/// Simple in-memory TTL cache for DESCRIBE responses.
pub struct DescribeCache {
    capacity: usize,
    entries: RwLock<HashMap<DescribeKey, CacheEntry>>,
    edits: AtomicU64,
    ttl: Duration,
}

impl DescribeCache {
    pub fn new(ttl_secs: u64) -> Self {
        Self {
            capacity: MAX_DESCRIBE_ENTRIES,
            entries: RwLock::new(HashMap::new()),
            edits: AtomicU64::new(0),
            ttl: Duration::from_secs(ttl_secs),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.ttl.as_secs() > 0
    }

    /// The key of a request made now. Take it before reading the model.
    pub fn key(
        &self,
        model_id: &str,
        entity: &str,
        band: &str,
        limit: usize,
        min_score: f32,
        verbose: bool,
    ) -> DescribeKey {
        DescribeKey {
            edits: self.edits.load(Ordering::SeqCst),
            model_id: model_id.to_string(),
            entity: entity.to_string(),
            band: band.to_string(),
            limit,
            min_score_bits: min_score.to_bits(),
            verbose,
        }
    }

    /// A shared model changed: no answer read before now is served again.
    ///
    /// Call it while still holding the lock the edit was made under. An answer
    /// already being computed is stored under a key taken before the edit,
    /// which no later request asks for.
    pub fn invalidate(&self) {
        self.edits.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut entries) = self.entries.write() {
            entries.clear();
        }
    }

    /// Get a cached value if it exists and hasn't expired.
    pub fn get(&self, key: &DescribeKey) -> Option<serde_json::Value> {
        let entries = self.entries.read().ok()?;
        let entry = entries.get(key)?;
        if entry.inserted_at.elapsed() < self.ttl {
            Some(entry.value.clone())
        } else {
            None
        }
    }

    /// Insert a value into the cache.
    pub fn put(&self, key: DescribeKey, value: serde_json::Value) {
        if let Ok(mut entries) = self.entries.write() {
            if entries.len() >= self.capacity && !entries.contains_key(&key) {
                let now = Instant::now();
                entries.retain(|_, e| now.duration_since(e.inserted_at) < self.ttl);
                make_room(&mut entries, self.capacity);
            }
            entries.insert(
                key,
                CacheEntry {
                    value,
                    inserted_at: Instant::now(),
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_when_ttl_zero() {
        let cache = DescribeCache::new(0);
        assert!(!cache.is_enabled());
    }

    #[test]
    fn enabled_when_ttl_nonzero() {
        let cache = DescribeCache::new(60);
        assert!(cache.is_enabled());
    }

    const KEY: (&str, &str, &str, usize, f32, bool) =
        ("model", "France", "knowledge", 20, 5.0, false);

    fn key(cache: &DescribeCache) -> DescribeKey {
        cache.key(KEY.0, KEY.1, KEY.2, KEY.3, KEY.4, KEY.5)
    }

    #[test]
    fn put_and_get() {
        let cache = DescribeCache::new(60);
        let value = serde_json::json!({"entity": "France"});
        assert_eq!(cache.get(&key(&cache)), None);
        cache.put(key(&cache), value.clone());
        assert_eq!(cache.get(&key(&cache)), Some(value));
    }

    #[test]
    fn a_full_cache_drops_its_oldest_answers() {
        let mut cache = DescribeCache::new(60);
        cache.capacity = 3;
        let key_of = |cache: &DescribeCache, entity: &str| {
            cache.key(KEY.0, entity, KEY.2, KEY.3, KEY.4, KEY.5)
        };
        for entity in ["a", "b", "c", "d"] {
            cache.put(key_of(&cache, entity), serde_json::json!(entity));
            // Entries are dropped by age, so give each its own instant.
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(cache.entries.read().unwrap().len(), 3);
        assert_eq!(cache.get(&key_of(&cache, "a")), None);
        assert!(cache.get(&key_of(&cache, "d")).is_some());
    }

    #[test]
    fn a_zero_ttl_returns_nothing() {
        let cache = DescribeCache::new(0);
        cache.put(key(&cache), serde_json::json!("val"));
        assert_eq!(cache.get(&key(&cache)), None);
    }

    #[test]
    fn every_parameter_is_part_of_the_key() {
        let cache = DescribeCache::new(60);
        let base = key(&cache);
        for other in [
            cache.key("other", KEY.1, KEY.2, KEY.3, KEY.4, KEY.5),
            cache.key(KEY.0, "Germany", KEY.2, KEY.3, KEY.4, KEY.5),
            cache.key(KEY.0, KEY.1, "syntax", KEY.3, KEY.4, KEY.5),
            cache.key(KEY.0, KEY.1, KEY.2, 21, KEY.4, KEY.5),
            cache.key(KEY.0, KEY.1, KEY.2, KEY.3, 5.9, KEY.5),
            cache.key(KEY.0, KEY.1, KEY.2, KEY.3, KEY.4, true),
            // The parts are kept apart, so moving text between them matters.
            cache.key("model:France", "", KEY.2, KEY.3, KEY.4, KEY.5),
        ] {
            assert_ne!(base, other);
        }
    }

    #[test]
    fn an_answer_stored_after_an_edit_is_not_served() {
        let cache = DescribeCache::new(60);
        // A request takes its key, and reads the model; then an edit lands.
        let before = key(&cache);
        cache.invalidate();
        cache.put(before, serde_json::json!("as it was"));
        assert_eq!(cache.get(&key(&cache)), None);
    }
}
