//! Ermittelt den aktuell freien Arbeitsspeicher. Der Forward-Pass nutzt den
//! Wert, um vor dem Lauf abzubrechen, wenn der geschätzte Bedarf nicht in den
//! freien RAM passt.

use sysinfo::System;

/// Freier (verfügbarer) Systemspeicher in Bytes, falls ermittelbar.
pub fn available_bytes() -> Option<u64> {
    let mut sys = System::new();
    sys.refresh_memory();
    let available = sys.available_memory();
    if available == 0 {
        None
    } else {
        Some(available)
    }
}
