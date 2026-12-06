use crate::frame_processor::BoundingBox;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{self, Write};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use tesseract::{PageSegMode, Tesseract};

const MAX_OCR_CACHE_BYTES: usize = 64 * 1024 * 1024;
const MAX_OCR_CACHE_ENTRIES: usize = 2_048;
const TESSERACT_SILENT_DEBUG_FILE: &str = "/dev/null";

#[derive(Default)]
struct OcrCacheState {
    entries: HashMap<u64, OcrCacheEntry>,
    bytes: usize,
    access_clock: u64,
}

struct OcrCacheEntry {
    width: usize,
    height: usize,
    rgb_crop: Vec<u8>,
    text: String,
    last_access: u64,
}

#[derive(Default)]
pub(crate) struct OcrCache {
    state: Mutex<OcrCacheState>,
}

impl OcrCache {
    fn get(
        &self,
        width: usize,
        height: usize,
        key: u64,
        matches_rgb: impl FnOnce(&[u8]) -> bool,
    ) -> Option<String> {
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        state.access_clock = state.access_clock.wrapping_add(1);
        let access_clock = state.access_clock;
        let entry = state.entries.get_mut(&key)?;
        if entry.width != width || entry.height != height || !matches_rgb(&entry.rgb_crop) {
            return None;
        }
        entry.last_access = access_clock;
        Some(entry.text.clone())
    }

    fn insert(&self, width: usize, height: usize, key: u64, rgb_crop: Vec<u8>, text: String) {
        let entry_bytes = rgb_crop.len().saturating_add(text.len());
        if entry_bytes > MAX_OCR_CACHE_BYTES {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());

        if let Some(entry) = state.entries.get(&key) {
            if entry.width == width && entry.height == height && entry.rgb_crop == rgb_crop {
                return;
            }
        }
        if let Some(replaced) = state.entries.remove(&key) {
            state.bytes -= replaced.rgb_crop.len() + replaced.text.len();
        }

        while state.entries.len() >= MAX_OCR_CACHE_ENTRIES
            || state.bytes.saturating_add(entry_bytes) > MAX_OCR_CACHE_BYTES
        {
            let oldest_key = state
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_access)
                .map(|(key, _)| *key);
            let Some(oldest_key) = oldest_key else {
                return;
            };
            if let Some(oldest) = state.entries.remove(&oldest_key) {
                state.bytes -= oldest.rgb_crop.len() + oldest.text.len();
            }
        }

        state.access_clock = state.access_clock.wrapping_add(1);
        let last_access = state.access_clock;
        state.bytes += entry_bytes;
        state.entries.insert(
            key,
            OcrCacheEntry {
                width,
                height,
                rgb_crop,
                text,
                last_access,
            },
        );
    }
}

fn ocr_cache_key_rgba(
    frame: &[u8],
    frame_width: usize,
    crop: &BoundingBox,
    crop_bottom: usize,
) -> u64 {
    let mut hasher = DefaultHasher::new();
    crop.width.hash(&mut hasher);
    crop.height.hash(&mut hasher);
    for y in crop.top..crop_bottom {
        let row_start = (y * frame_width + crop.left) * 4;
        let row_end = row_start + crop.width * 4;
        frame[row_start..row_end].hash(&mut hasher);
    }
    hasher.finish()
}

enum OcrBackend {
    Process,
    Library(Option<Tesseract>),
}

pub(crate) struct OcrSession<'cache> {
    backend: OcrBackend,
    cache: &'cache OcrCache,
    verbose: bool,
}

impl<'cache> OcrSession<'cache> {
    pub(crate) fn new(use_tesseract_library: bool, verbose: bool, cache: &'cache OcrCache) -> Self {
        let backend = if use_tesseract_library {
            OcrBackend::Library(None)
        } else {
            OcrBackend::Process
        };
        Self {
            backend,
            cache,
            verbose,
        }
    }

    pub(crate) fn recognize(
        &mut self,
        frame: &[u8],
        frame_width: usize,
        frame_height: usize,
        crop: &BoundingBox,
        frame_number: u64,
    ) -> Option<String> {
        self.recognize_with_validator(
            frame,
            frame_width,
            frame_height,
            crop,
            frame_number,
            is_valid_ocr_text,
        )
    }

    pub(crate) fn recognize_item_name(
        &mut self,
        frame: &[u8],
        frame_width: usize,
        frame_height: usize,
        crop: &BoundingBox,
        frame_number: u64,
    ) -> Option<String> {
        self.recognize_with_validator(
            frame,
            frame_width,
            frame_height,
            crop,
            frame_number,
            is_valid_item_name,
        )
    }

    pub(crate) fn recognize_message(
        &mut self,
        frame: &[u8],
        frame_width: usize,
        frame_height: usize,
        crop: &BoundingBox,
        frame_number: u64,
    ) -> Option<String> {
        self.recognize_with_validator(
            frame,
            frame_width,
            frame_height,
            crop,
            frame_number,
            is_valid_message,
        )
    }

    fn recognize_with_validator(
        &mut self,
        frame: &[u8],
        frame_width: usize,
        frame_height: usize,
        crop: &BoundingBox,
        frame_number: u64,
        validate: fn(&str) -> bool,
    ) -> Option<String> {
        let text = ocr_result_or_empty(
            recognize_text_inner(
                frame,
                frame_width,
                frame_height,
                crop,
                &mut self.backend,
                self.cache,
                self.verbose,
            ),
            frame_number,
            crop,
        )
        .trim()
        .to_string();
        (validate(&text) && !text.is_empty()).then_some(text)
    }
}

fn is_valid_item_name(text: &str) -> bool {
    text.chars().all(is_valid_item_name_char)
}

fn is_valid_item_name_char(character: char) -> bool {
    character.is_alphanumeric()
        || matches!(
            character,
            ' ' | ',' | '-' | '\'' | '[' | ']' | '(' | ')'
                | '\u{0300}'..='\u{036f}' | '\u{2010}'..='\u{2015}'
                | '\u{2018}' | '\u{2019}'
        )
}

/// Banner messages such as "Invaded by Millicent!" add sentence punctuation to item names.
fn is_valid_message(text: &str) -> bool {
    text.chars().all(|character| {
        matches!(character, '!' | '?' | '.' | ':') || is_valid_item_name_char(character)
    })
}

fn is_valid_ocr_text(text: &str) -> bool {
    text.bytes().all(|character| {
        character.is_ascii_alphanumeric()
            || matches!(character, b'\'' | b',' | b' ' | b'(' | b')')
    })
}

fn ocr_result_or_empty(
    result: io::Result<String>,
    frame_number: u64,
    crop: &BoundingBox,
) -> String {
    result.unwrap_or_else(|error| {
        eprintln!(
            "OCR failed on frame {frame_number} crop x={} y={} width={} height={}: {error}",
            crop.left, crop.top, crop.width, crop.height
        );
        String::new()
    })
}

fn recognize_text_inner(
    frame: &[u8],
    frame_width: usize,
    frame_height: usize,
    crop: &BoundingBox,
    backend: &mut OcrBackend,
    ocr_cache: &OcrCache,
    verbose: bool,
) -> io::Result<String> {
    if !crop_is_large_enough(crop) {
        return Ok(String::new());
    }
    let (crop_right, crop_bottom) = validate_rgba_crop(frame, frame_width, frame_height, crop)?;
    let rgb_len = crop_rgb_len(crop)?;
    let cache_key = (rgb_len <= MAX_OCR_CACHE_BYTES)
        .then(|| ocr_cache_key_rgba(frame, frame_width, crop, crop_bottom));
    if let Some(cache_key) = cache_key {
        if let Some(text) = ocr_cache.get(crop.width, crop.height, cache_key, |rgb_crop| {
            rgb_crop_matches_rgba(rgb_crop, frame, frame_width, crop, crop_right, crop_bottom)
        }) {
            return Ok(text);
        }
    }
    let rgb_crop = crop_rgba_to_rgb_with_bounds(frame, frame_width, crop, crop_right, crop_bottom)?;
    let text = match backend {
        OcrBackend::Process => recognize_text_with_process(&rgb_crop, crop, verbose),
        OcrBackend::Library(engine) => {
            recognize_text_with_library(engine, &rgb_crop, crop, verbose)
        }
    }?;
    if let Some(cache_key) = cache_key {
        ocr_cache.insert(crop.width, crop.height, cache_key, rgb_crop, text.clone());
    }
    Ok(text)
}

fn rgb_crop_matches_rgba(
    rgb_crop: &[u8],
    frame: &[u8],
    frame_width: usize,
    crop: &BoundingBox,
    crop_right: usize,
    crop_bottom: usize,
) -> bool {
    let Some(expected_len) = crop
        .width
        .checked_mul(crop.height)
        .and_then(|pixels| pixels.checked_mul(3))
    else {
        return false;
    };
    if rgb_crop.len() != expected_len {
        return false;
    }

    let mut rgb_offset = 0;
    for y in crop.top..crop_bottom {
        for x in crop.left..crop_right {
            let pixel = (y * frame_width + x) * 4;
            if frame[pixel..pixel + 3] != rgb_crop[rgb_offset..rgb_offset + 3] {
                return false;
            }
            rgb_offset += 3;
        }
    }
    true
}

fn crop_is_large_enough(crop: &BoundingBox) -> bool {
    crop.width >= 20 && crop.height >= 5
}

fn crop_rgb_len(crop: &BoundingBox) -> io::Result<usize> {
    crop.width
        .checked_mul(crop.height)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "crop dimensions overflow"))
}

fn recognize_text_with_process(
    rgb_crop: &[u8],
    crop: &BoundingBox,
    verbose: bool,
) -> io::Result<String> {
    let mut command = Command::new("tesseract");
    command.args(["stdin", "stdout", "--psm", "7"]);
    if !verbose {
        command.args(["-c", "debug_file=/dev/null"]);
    }
    let mut tesseract = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let mut stdin = tesseract.stdin.take().ok_or_else(|| {
        io::Error::new(io::ErrorKind::BrokenPipe, "failed to open Tesseract stdin")
    })?;
    write!(stdin, "P6\n{} {}\n255\n", crop.width, crop.height)?;
    stdin.write_all(rgb_crop)?;
    drop(stdin);

    let output = tesseract.wait_with_output()?;
    if !output.status.success() {
        return Err(io::Error::new(
            io::ErrorKind::Other,
            format!(
                "Tesseract exited with status {}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            ),
        ));
    }

    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn recognize_text_with_library(
    engine: &mut Option<Tesseract>,
    rgb_crop: &[u8],
    crop: &BoundingBox,
    verbose: bool,
) -> io::Result<String> {
    let frame_width = i32::try_from(crop.width)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error.to_string()))?;
    let frame_height = i32::try_from(crop.height)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error.to_string()))?;
    let bytes_per_line = frame_width
        .checked_mul(3)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "OCR crop row is too large"))?;
    let engine_instance = match engine.take() {
        Some(engine_instance) => engine_instance,
        None => {
            let engine_instance = Tesseract::new(None, Some("eng"))
                .map_err(|error| io::Error::new(io::ErrorKind::Other, error.to_string()))?;
            if verbose {
                engine_instance
            } else {
                engine_instance
                    .set_variable("debug_file", TESSERACT_SILENT_DEBUG_FILE)
                    .map_err(|error| io::Error::new(io::ErrorKind::Other, error.to_string()))?
            }
        }
    };
    let result = (|| {
        let mut engine_instance = engine_instance
            .set_frame(rgb_crop, frame_width, frame_height, 3, bytes_per_line)
            .map_err(|error| io::Error::new(io::ErrorKind::Other, error.to_string()))?;
        engine_instance.set_page_seg_mode(PageSegMode::PsmSingleLine);
        let mut engine_instance = engine_instance
            .recognize()
            .map_err(|error| io::Error::new(io::ErrorKind::Other, error.to_string()))?;
        let text = engine_instance
            .get_text()
            .map_err(|error| io::Error::new(io::ErrorKind::Other, error.to_string()))?;
        Ok((engine_instance, text))
    })();

    match result {
        Ok((engine_instance, text)) => {
            *engine = Some(engine_instance);
            Ok(text)
        }
        Err(error) => Err(error),
    }
}

fn validate_rgba_crop(
    frame: &[u8],
    frame_width: usize,
    frame_height: usize,
    crop: &BoundingBox,
) -> io::Result<(usize, usize)> {
    let frame_len = frame_width
        .checked_mul(frame_height)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "frame dimensions overflow"))?;
    let crop_right = crop
        .left
        .checked_add(crop.width)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "crop dimensions overflow"))?;
    let crop_bottom = crop
        .top
        .checked_add(crop.height)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "crop dimensions overflow"))?;
    if crop.width == 0
        || crop.height == 0
        || frame.len() < frame_len
        || crop_right > frame_width
        || crop_bottom > frame_height
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "OCR crop is outside the RGBA frame",
        ));
    }

    Ok((crop_right, crop_bottom))
}

fn crop_rgba_to_rgb_with_bounds(
    frame: &[u8],
    frame_width: usize,
    crop: &BoundingBox,
    crop_right: usize,
    crop_bottom: usize,
) -> io::Result<Vec<u8>> {
    let rgb_len = crop
        .width
        .checked_mul(crop.height)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "crop dimensions overflow"))?;
    let mut rgb = Vec::with_capacity(rgb_len);
    for y in crop.top..crop_bottom {
        for x in crop.left..crop_right {
            let pixel = (y * frame_width + x) * 4;
            rgb.extend_from_slice(&frame[pixel..pixel + 3]);
        }
    }
    Ok(rgb)
}

#[cfg(test)]
mod tests {
    use super::{
        crop_is_large_enough, crop_rgba_to_rgb_with_bounds, is_valid_message, is_valid_ocr_text,
        is_valid_item_name, ocr_cache_key_rgba, ocr_result_or_empty, recognize_text_inner,
        validate_rgba_crop, OcrBackend, OcrCache, OcrSession, MAX_OCR_CACHE_ENTRIES,
    };
    use crate::frame_processor::BoundingBox;

    #[test]
    fn caches_only_identical_rgb_crops_with_matching_dimensions() {
        let cache = OcrCache::default();
        cache.insert(5, 5, 1, vec![1, 2, 3], "cached".to_string());

        assert_eq!(
            cache.get(5, 5, 1, |rgb| rgb == [1, 2, 3]),
            Some("cached".to_string())
        );
        assert_eq!(cache.get(3, 5, 1, |_| true), None);
        assert_eq!(cache.get(5, 5, 1, |rgb| rgb == [1, 2, 4]), None);
    }

    #[test]
    fn evicts_least_recently_used_crop_when_cache_is_full() {
        let cache = OcrCache::default();
        let crop_bytes = |index: u64| {
            let mut bytes = vec![0; 75];
            bytes[..8].copy_from_slice(&index.to_le_bytes());
            bytes
        };

        cache.insert(5, 5, 0, crop_bytes(0), "zero".to_string());
        cache.insert(5, 5, 1, crop_bytes(1), "one".to_string());
        assert_eq!(cache.get(5, 5, 0, |_| true), Some("zero".to_string()));
        for index in 2..MAX_OCR_CACHE_ENTRIES as u64 {
            cache.insert(5, 5, index, crop_bytes(index), index.to_string());
        }

        cache.insert(
            5,
            5,
            MAX_OCR_CACHE_ENTRIES as u64,
            crop_bytes(MAX_OCR_CACHE_ENTRIES as u64),
            "newest".to_string(),
        );

        assert_eq!(cache.get(5, 5, 0, |_| true), Some("zero".to_string()));
        assert_eq!(cache.get(5, 5, 1, |_| true), None);
        assert_eq!(
            cache.get(5, 5, MAX_OCR_CACHE_ENTRIES as u64, |_| true),
            Some("newest".to_string())
        );
    }

    #[test]
    fn returns_cached_text_without_running_ocr() {
        let width = 20;
        let height = 5;
        let frame = vec![127; width * height * 4];
        let crop = BoundingBox {
            left: 0,
            top: 0,
            width,
            height,
        };
        let (crop_right, crop_bottom) = validate_rgba_crop(&frame, width, height, &crop).unwrap();
        let rgb_crop =
            crop_rgba_to_rgb_with_bounds(&frame, width, &crop, crop_right, crop_bottom).unwrap();
        let key = ocr_cache_key_rgba(&frame, width, &crop, height);
        let cache = OcrCache::default();
        cache.insert(width, height, key, rgb_crop, "cached".to_string());
        let mut session = OcrSession::new(true, false, &cache);

        assert_eq!(
            session.recognize(&frame, width, height, &crop, 1),
            Some("cached".to_string())
        );
    }

    #[test]
    fn skips_crops_narrower_than_twenty_pixels_without_ocr_error() {
        let frame = vec![255; 5 * 5 * 4];
        let crop = BoundingBox {
            left: 0,
            top: 0,
            width: 4,
            height: 5,
        };
        let cache = OcrCache::default();
        let mut session = OcrSession::new(false, false, &cache);
        let mut backend = OcrBackend::Process;

        assert_eq!(session.recognize(&frame, 5, 5, &crop, 1), None);
        assert!(
            recognize_text_inner(&frame, 5, 5, &crop, &mut backend, &cache, false)
                .unwrap()
                .is_empty()
        );
        assert!(!crop_is_large_enough(&crop));
        assert!(!crop_is_large_enough(&BoundingBox {
            width: 19,
            height: 5,
            ..crop
        }));
        assert!(!crop_is_large_enough(&BoundingBox {
            width: 20,
            height: 4,
            ..crop
        }));
        assert!(crop_is_large_enough(&BoundingBox {
            width: 20,
            height: 5,
            ..crop
        }));
    }

    #[test]
    fn converts_rgba_crop_to_rgb_for_tesseract() {
        let frame: Vec<u8> = (0..24).collect();
        let crop = BoundingBox {
            left: 1,
            top: 0,
            width: 2,
            height: 2,
        };
        let (crop_right, crop_bottom) = validate_rgba_crop(&frame, 3, 2, &crop).unwrap();

        assert_eq!(
            crop_rgba_to_rgb_with_bounds(&frame, 3, &crop, crop_right, crop_bottom).unwrap(),
            vec![4, 5, 6, 8, 9, 10, 16, 17, 18, 20, 21, 22]
        );
    }

    #[test]
    fn does_not_propagate_ocr_failures() {
        let text = ocr_result_or_empty(
            Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                "simulated Tesseract failure",
            )),
            7,
            &BoundingBox {
                left: 10,
                top: 20,
                width: 30,
                height: 40,
            },
        );

        assert!(text.is_empty());
    }

    #[test]
    fn accepts_only_ascii_letters_digits_and_supported_plain_text_punctuation() {
        assert!(is_valid_ocr_text("A12 Ranni's Rise, West (North)"));
        assert!(is_valid_ocr_text(""));
        assert!(!is_valid_ocr_text("West-E"));
        assert!(!is_valid_ocr_text("Liurnia."));
        assert!(!is_valid_ocr_text("Café"));
    }

    #[test]
    fn messages_allow_parentheses_with_existing_punctuation() {
        assert!(is_valid_message("Invaded by Millicent (Blue)!"));
        assert!(is_valid_message("Location: West (North)?"));
    }

    #[test]
    fn item_names_have_a_separate_utf8_character_set() {
        for name in [
            "Lizard Greatsword",
            "Grave Glovewort [5]",
            "Sword (Unique)",
            "Cafe\u{301}, Epee-2",
            "\u{00c9}p\u{00e9}e d\u{2019}acier\u{2014}3",
        ] {
            assert!(is_valid_item_name(name), "{name}");
        }
        for name in ["Sword!", "Sword/Shield", "Sword\nShield", "Sword\u{fffd}"] {
            assert!(!is_valid_item_name(name), "{name}");
        }
        let frame = vec![127; 20 * 5 * 4];
        let crop = BoundingBox {
            left: 0,
            top: 0,
            width: 20,
            height: 5,
        };
        let cache = OcrCache::default();
        let key = ocr_cache_key_rgba(&frame, 20, &crop, 5);
        let name = "\u{00c9}p\u{00e9}e, d'acier [5]-2";
        cache.insert(20, 5, key, vec![127; 20 * 5 * 3], name.to_string());
        let mut session = OcrSession::new(true, false, &cache);
        assert_eq!(session.recognize(&frame, 20, 5, &crop, 1), None);
        assert_eq!(
            session
                .recognize_item_name(&frame, 20, 5, &crop, 1)
                .as_deref(),
            Some(name)
        );
    }
}
