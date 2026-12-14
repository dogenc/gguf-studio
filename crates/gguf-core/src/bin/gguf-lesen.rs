//! Textausgabe auch auf Rechnern ohne grafische Oberfläche.
fn main() -> anyhow::Result<()> {
    let pfad = std::env::args_os()
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("Verwendung: gguf-lesen DATEI.gguf"))?;
    println!(
        "{}",
        gguf_core::spar::Profil::lesen(std::path::Path::new(&pfad))?.bericht()
    );
    Ok(())
}
