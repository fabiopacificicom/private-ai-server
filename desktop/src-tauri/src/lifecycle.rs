use std::fs;
use std::io::ErrorKind;
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tauri::{Manager, WebviewWindow};

use crate::{probe_health, server_binary_path, SERVER_URL};

const HEALTH_URL: &str = "http://127.0.0.1:8005/health";
const STARTUP_VALUE: &str = "PrivateAI-Desktop";
const STARTUP_KEY: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ControlSettings {
    pub external: bool,
    pub start_command: String,
    pub stop_command: String,
    restart_pending: bool,
    stop_file: Option<PathBuf>,
}

pub struct ControlState {
    path: PathBuf,
    settings: Mutex<ControlSettings>,
    operation: Mutex<()>,
}

impl ControlState {
    pub fn load(app: &tauri::AppHandle) -> Result<Self, String> {
        let directory = app.path().app_config_dir().map_err(|e| e.to_string())?;
        fs::create_dir_all(&directory).map_err(|e| format!("Cannot create desktop settings directory: {e}"))?;
        let path = directory.join("server-control.json");
        let settings = match fs::read(&path) {
            Ok(contents) => serde_json::from_slice(&contents)
                .map_err(|e| format!("Cannot read {}: {e}", path.display()))?,
            Err(error) if error.kind() == ErrorKind::NotFound => ControlSettings::default(),
            Err(error) => return Err(format!("Cannot read {}: {error}", path.display())),
        };
        Ok(Self { path, settings: Mutex::new(settings), operation: Mutex::new(()) })
    }

    fn save(&self, settings: &ControlSettings) -> Result<(), String> {
        let contents = serde_json::to_vec_pretty(settings).map_err(|e| e.to_string())?;
        let temporary = self.path.with_extension(format!("{}.tmp", std::process::id()));
        fs::write(&temporary, contents).map_err(|e| format!("Cannot save desktop settings: {e}"))?;
        if let Err(error) = fs::rename(&temporary, &self.path) {
            let _ = fs::remove_file(&temporary);
            return Err(format!("Cannot replace desktop settings: {error}"));
        }
        Ok(())
    }
}

pub fn require_local(window: &WebviewWindow, expected_label: &str) -> Result<(), String> {
    let url = window.url().map_err(|e| format!("Cannot verify desktop window: {e}"))?;
    let embedded = (matches!(url.scheme(), "http" | "https") && url.host_str() == Some("tauri.localhost"))
        || (url.scheme() == "tauri" && url.host_str() == Some("localhost"));
    let development = cfg!(debug_assertions)
        && url.scheme() == "http"
        && url.host_str() == Some("localhost")
        && url.port() == Some(1420);
    if window.label() != expected_label || !(embedded || development) {
        return Err("This action is available only in the local desktop interface.".to_string());
    }
    Ok(())
}

pub fn settings(state: &ControlState) -> Result<ControlSettings, String> {
    state.settings.lock().map(|settings| settings.clone()).map_err(|e| e.to_string())
}

fn commit_settings(state: &ControlState, updated: ControlSettings) -> Result<(), String> {
    let mut current = state.settings.lock().map_err(|e| e.to_string())?;
    state.save(&updated)?;
    *current = updated;
    Ok(())
}

pub fn update_settings(state: &ControlState, external: bool, start: String, stop: String) -> Result<(), String> {
    let _operation = state.operation.try_lock().map_err(|_| "A server operation is already in progress.".to_string())?;
    if external && (start.trim().is_empty() || stop.trim().is_empty()) {
        return Err("External control requires both start and stop commands.".to_string());
    }
    if [start.as_str(), stop.as_str()].iter().any(|command| {
        command.len() > 4096 || command.contains(['\0', '\r', '\n'])
    }) {
        return Err("Commands must be single lines of at most 4096 characters.".to_string());
    }
    let mut updated = settings(state)?;
    updated.external = external;
    updated.start_command = start.trim().to_string();
    updated.stop_command = stop.trim().to_string();
    commit_settings(state, updated)
}

fn port_open() -> Result<bool, String> {
    let address = SocketAddr::from(([127, 0, 0, 1], 8005));
    match TcpStream::connect_timeout(&address, Duration::from_millis(500)) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == ErrorKind::ConnectionRefused => Ok(false),
        Err(error) => Err(format!("Cannot check the local server port: {error}")),
    }
}

fn wait_for_server(running: bool, timeout: Duration) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    loop {
        let open = port_open()?;
        if running && open && probe_health(HEALTH_URL).is_ok() {
            return Ok(());
        }
        if !running && !open {
            return Ok(());
        }
        if Instant::now() >= deadline {
            let state = if running { "become healthy" } else { "stop listening" };
            return Err(format!("The server did not {state} on port 8005 within {} seconds.", timeout.as_secs()));
        }
        thread::sleep(Duration::from_millis(500));
    }
}

#[cfg(windows)]
fn command_line(command: &str) -> Command {
    use std::os::windows::process::CommandExt;
    let mut process = Command::new("cmd.exe");
    process.args(["/D", "/C", command]).creation_flags(0x08000000);
    process
}

#[cfg(not(windows))]
fn command_line(command: &str) -> Command {
    let mut process = Command::new("sh");
    process.args(["-c", command]);
    process
}

fn run_external(command: &str, wait: bool) -> Result<(), String> {
    let mut child = command_line(command)
        .stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null())
        .spawn().map_err(|e| format!("Cannot run the configured server command: {e}"))?;
    let deadline = Instant::now() + Duration::from_secs(if wait { 30 } else { 2 });
    loop {
        if let Some(status) = child.try_wait().map_err(|e| format!("Cannot check server command: {e}"))? {
            return if status.success() { Ok(()) } else { Err(format!("Server command exited with {status}.")) };
        }
        if Instant::now() >= deadline {
            return if wait {
                Err("The stop command is still running after 30 seconds; the desktop remains open.".to_string())
            } else {
                Ok(())
            };
        }
        thread::sleep(Duration::from_millis(100));
    }
}

fn start_bundled(app: &tauri::AppHandle, state: &ControlState, settings: &mut ControlSettings) -> Result<(), String> {
    let executable = server_binary_path(app.clone())?;
    let directory = Path::new(&executable).parent().ok_or("Bundled server has no parent directory.")?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e| e.to_string())?.as_nanos();
    let stop_file = state.path.parent().ok_or("Desktop settings have no parent directory.")?
        .join(format!("stop-{}-{stamp}.request", std::process::id()));
    let mut updated = settings.clone();
    updated.stop_file = Some(stop_file.clone());
    commit_settings(state, updated.clone())?;
    *settings = updated;
    Command::new(&executable)
        .current_dir(directory)
        .env("PAI_DESKTOP_STOP_FILE", stop_file)
        .args(["--port", "8005"])
        .spawn().map_err(|e| format!("Cannot start bundled server '{executable}': {e}"))?;
    Ok(())
}

pub fn ensure_server(app: &tauri::AppHandle, only_if_requested: bool) -> Result<String, String> {
    let state = app.state::<ControlState>();
    let _operation = state.operation.try_lock().map_err(|_| "A server operation is already in progress.".to_string())?;
    let mut settings = settings(&state)?;
    if only_if_requested && !settings.restart_pending && !std::env::args().any(|arg| arg == "--autostart") {
        return Ok("No server restart requested.".to_string());
    }
    if !port_open()? {
        if settings.external {
            if settings.start_command.is_empty() {
                return Err("Configure the external server start and stop commands first.".to_string());
            }
            run_external(&settings.start_command, false)?;
        } else {
            start_bundled(app, &state, &mut settings)?;
        }
    }
    wait_for_server(true, Duration::from_secs(120))?;
    let mut updated = settings.clone();
    updated.restart_pending = false;
    commit_settings(&state, updated)?;
    Ok(format!("Server is healthy at {SERVER_URL}."))
}

fn bundled_stop_path<'a>(state: &ControlState, settings: &'a ControlSettings) -> Result<&'a Path, String> {
    let stop_file = settings.stop_file.as_ref().ok_or(
        "This server was not started by the desktop. Configure external server control before stopping it."
    )?;
    let name = stop_file.file_name().and_then(|name| name.to_str()).unwrap_or("");
    if stop_file.parent() != state.path.parent() || !name.starts_with("stop-") || !name.ends_with(".request") {
        return Err("The saved desktop shutdown request path is invalid.".to_string());
    }
    Ok(stop_file)
}

fn request_bundled_stop(stop_file: &Path) -> Result<(), String> {
    match fs::OpenOptions::new().write(true).create_new(true).open(stop_file) {
        Ok(_) => Ok(()),
        Err(error) if error.kind() == ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(format!("Cannot request server shutdown: {error}")),
    }
}

pub fn stop_server(app: &tauri::AppHandle) -> Result<(), String> {
    let state = app.state::<ControlState>();
    let _operation = state.operation.try_lock().map_err(|_| "A server operation is already in progress.".to_string())?;
    let settings = settings(&state)?;
    if settings.external && (settings.start_command.is_empty() || settings.stop_command.is_empty()) {
        return Err("Configure both external start and stop commands before stopping the server.".to_string());
    }
    let open = port_open()?;
    let stop_file = if open && !settings.external {
        Some(bundled_stop_path(&state, &settings)?.to_path_buf())
    } else {
        None
    };
    if open && settings.external {
        run_external(&settings.stop_command, true)?;
    }
    let mut updated = settings.clone();
    updated.restart_pending = true;
    commit_settings(&state, updated)?;
    if let Some(stop_file) = stop_file {
        if let Err(error) = request_bundled_stop(&stop_file) {
            commit_settings(&state, settings).map_err(|rollback| format!("{error} Could not restore restart state: {rollback}"))?;
            return Err(error);
        }
    }
    wait_for_server(false, Duration::from_secs(30))?;
    Ok(())
}

#[cfg(windows)]
fn startup_entry() -> Result<Option<String>, String> {
    let output = Command::new("reg.exe").args(["query", STARTUP_KEY, "/v", STARTUP_VALUE])
        .output().map_err(|e| format!("Cannot query Windows sign-in settings: {e}"))?;
    if !output.status.success() {
        let key = Command::new("reg.exe").args(["query", STARTUP_KEY]).output()
            .map_err(|e| format!("Cannot query Windows sign-in settings: {e}"))?;
        return if key.status.success() { Ok(None) } else { Err("Cannot access Windows sign-in settings.".to_string()) };
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let line = text.lines().find(|line| line.trim_start().starts_with(STARTUP_VALUE))
        .ok_or("Cannot parse Windows sign-in entry.")?;
    let (_, value) = line.split_once("REG_SZ").ok_or("Unsupported Windows sign-in entry type.")?;
    Ok(Some(value.trim().to_string()))
}

fn expected_startup_entry() -> Result<String, String> {
    let executable = std::env::current_exe().map_err(|e| format!("Cannot locate desktop executable: {e}"))?;
    Ok(format!("\"{}\" --autostart", executable.display()))
}

#[cfg(windows)]
pub fn autostart_enabled() -> Result<bool, String> {
    let expected = expected_startup_entry()?;
    match startup_entry()? {
        None => Ok(false),
        Some(entry) if entry.eq_ignore_ascii_case(&expected) => Ok(true),
        Some(_) => Err("Another installation owns the PrivateAI-Desktop sign-in entry; it will not be changed.".to_string()),
    }
}

#[cfg(not(windows))]
pub fn autostart_enabled() -> Result<bool, String> {
    Err("Desktop sign-in startup is available on Windows only.".to_string())
}

#[cfg(windows)]
pub fn set_autostart(enabled: bool) -> Result<(), String> {
    let current = autostart_enabled()?;
    if current == enabled {
        return Ok(());
    }
    let mut process = Command::new("reg.exe");
    if enabled {
        process.args(["add", STARTUP_KEY, "/v", STARTUP_VALUE, "/t", "REG_SZ", "/d", &expected_startup_entry()?, "/f"]);
    } else {
        process.args(["delete", STARTUP_KEY, "/v", STARTUP_VALUE, "/f"]);
    }
    let output = process.output().map_err(|e| format!("Cannot update Windows sign-in settings: {e}"))?;
    if !output.status.success() {
        return Err(format!("Cannot update Windows sign-in settings: {}", String::from_utf8_lossy(&output.stderr).trim()));
    }
    if autostart_enabled()? != enabled {
        return Err("Windows did not retain the requested sign-in setting.".to_string());
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn set_autostart(_enabled: bool) -> Result<(), String> {
    Err("Desktop sign-in startup is available on Windows only.".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_state() -> ControlState {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let directory = std::env::temp_dir().join(format!("pai-control-test-{}-{stamp}", std::process::id()));
        fs::create_dir(&directory).unwrap();
        ControlState {
            path: directory.join("settings.json"),
            settings: Mutex::new(ControlSettings {
                restart_pending: true,
                stop_file: Some(directory.join("stop-test.request")),
                ..ControlSettings::default()
            }),
            operation: Mutex::new(()),
        }
    }

    #[test]
    fn external_profile_is_validated_and_persisted_without_losing_restart_state() {
        let state = test_state();
        assert!(update_settings(&state, true, String::new(), "stop".into()).is_err());
        assert!(update_settings(&state, true, "start\nanother".into(), "stop".into()).is_err());
        assert!(!state.path.exists());

        update_settings(&state, true, " start ".into(), " stop ".into()).unwrap();
        let saved: ControlSettings = serde_json::from_slice(&fs::read(&state.path).unwrap()).unwrap();
        assert!(saved.external);
        assert_eq!(saved.start_command, "start");
        assert_eq!(saved.stop_command, "stop");
        assert!(saved.restart_pending);
        assert_eq!(saved.stop_file, settings(&state).unwrap().stop_file);
        update_settings(&state, false, String::new(), String::new()).unwrap();
        let saved: ControlSettings = serde_json::from_slice(&fs::read(&state.path).unwrap()).unwrap();
        assert!(!saved.external);
        assert!(saved.restart_pending);
        fs::remove_file(&state.path).unwrap();
        fs::remove_dir(state.path.parent().unwrap()).unwrap();
    }

    #[test]
    fn bundled_stop_accepts_only_its_own_request_path() {
        let state = test_state();
        let mut settings = settings(&state).unwrap();
        let stop_file = bundled_stop_path(&state, &settings).unwrap().to_path_buf();
        request_bundled_stop(&stop_file).unwrap();
        assert!(stop_file.exists());
        fs::write(&stop_file, b"preserve").unwrap();
        request_bundled_stop(&stop_file).unwrap();
        assert_eq!(fs::read(&stop_file).unwrap(), b"preserve");
        settings.stop_file = Some(state.path.parent().unwrap().join("unrelated.txt"));
        assert!(bundled_stop_path(&state, &settings).is_err());
        fs::remove_file(stop_file).unwrap();
        fs::remove_dir(state.path.parent().unwrap()).unwrap();
    }

    #[test]
    fn settings_cannot_change_while_a_server_operation_is_running() {
        let state = test_state();
        let operation = state.operation.lock().unwrap();
        assert!(update_settings(&state, false, String::new(), String::new()).is_err());
        drop(operation);
        fs::remove_dir(state.path.parent().unwrap()).unwrap();
    }
}
