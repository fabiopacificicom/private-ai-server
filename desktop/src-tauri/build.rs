fn main() {
    // Generate the context with the configured development or embedded assets.
    if let Err(e) = tauri_build::try_build(
        tauri_build::Attributes::new()
            .codegen(tauri_build::CodegenContext::new()),
    ) {
        panic!("failed to run tauri build script codegen: {e:#}");
    }
}
