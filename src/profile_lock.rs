use std::path::Path;

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[derive(Debug)]
pub struct ProfileLease {
    file: std::fs::File,
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
#[derive(Debug)]
pub struct ProfileLease;

impl ProfileLease {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[allow(unsafe_code)]
    pub fn inherit_on_command(&self, command: &mut tokio::process::Command) {
        use std::os::unix::io::AsRawFd;
        let raw_fd = self.file.as_raw_fd();
        // SAFETY: `fcntl(raw_fd, F_SETFD, 0)` is POSIX async-signal-safe and clears
        // FD_CLOEXEC only in the forked child before exec without clobbering any other fd
        // (such as Rust std's internal exec-error pipe).
        unsafe {
            command.pre_exec(move || {
                if libc::fcntl(raw_fd, libc::F_SETFD, 0) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    pub fn inherit_on_command(&self, _command: &mut tokio::process::Command) {}
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
pub fn lock_profile(path: &Path) -> Result<ProfileLease, String> {
    use std::fs::OpenOptions;
    use std::os::unix::fs::OpenOptionsExt;
    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true).mode(0o600);
    let file = options
        .open(path)
        .map_err(|err| format!("{}: {err}", path.display()))?;
    file.try_lock()
        .map_err(|err| format!("{}: {err}", path.display()))?;
    Ok(ProfileLease { file })
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub fn lock_profile(_path: &Path) -> Result<ProfileLease, String> {
    Err("managed profiles require Linux or macOS".to_string())
}
